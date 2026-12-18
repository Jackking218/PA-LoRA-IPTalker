#!/usr/bin/env python3
"""PA-LoRA v2 Pillar A: Stable Geometry, Lip-Safe Roll-Aligned CPAM v2,
Target-Coupled PARA, Dynamic Pose+Illum Ref Bank, and Local Jaw/Mouth Paste-Back."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import medfilt, savgol_filter
from scipy.spatial import ConvexHull

# Canonical landmark groups matching upstream IPTalker / EXP-20261126-01
LEFT_FACE_INDEX = [164, 167, 165, 172, 136, 150, 149, 176, 148, 152]
RIGHT_FACE_INDEX = [164, 393, 391, 397, 365, 379, 378, 400, 377, 152]
MOUTH_AROUND_INDEX = [164, 393, 391, 436, 432, 422, 424, 418, 421, 200, 201, 194, 204, 202, 212, 216, 165, 167]
MOUTH_INDEX = [0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61, 185, 40, 39, 37]
LIP_INDEX = [
    76, 62, 78, 184, 183, 191, 74, 42, 80, 73, 41, 81, 72, 38, 82, 11, 12, 13,
    302, 268, 312, 303, 271, 311, 304, 272, 310, 408, 407, 415, 95, 96, 77,
    88, 89, 90, 178, 179, 180, 87, 86, 85, 14, 15, 16, 317, 316, 315, 402,
    403, 404, 318, 319, 320, 324, 325, 307, 308, 292, 306,
]
CHIN_INDEX = [135, 210, 169, 211, 170, 32, 140, 208, 171, 199, 175, 428, 396, 262, 369, 431, 395, 430, 364]
NOSE_DOWN_INDEX = [147, 205, 203, 166, 20, 242, 141, 94, 370, 462, 250, 392, 423, 425, 376]

ALL_MOUTH_INDEX = (
    LEFT_FACE_INDEX + RIGHT_FACE_INDEX + MOUTH_AROUND_INDEX +
    MOUTH_INDEX + LIP_INDEX + CHIN_INDEX + NOSE_DOWN_INDEX
)
COMPACT_MOUTH_INDEX = MOUTH_AROUND_INDEX + MOUTH_INDEX + LIP_INDEX + [199, 175]
MOUTH_LIP_INDEX = sorted(set(MOUTH_INDEX + LIP_INDEX))

# Rigid upper-face 7 landmarks (no mouth corners 61/291, no chin 152), calibrated on val_ok
RIGID_UPPER_IDS = (1, 168, 10, 33, 263, 133, 362)
RIGID_UPPER_MODEL_PTS = np.array(
    [
        (0.0, 0.0, 0.0),         # 1: nose tip
        (0.0, 175.0, -75.0),     # 168: nose bridge / sellion
        (0.0, 390.0, -150.0),    # 10: forehead top
        (-225.0, 170.0, -135.0), # 33: left eye outer
        (225.0, 170.0, -135.0),  # 263: right eye outer
        (-92.0, 165.0, -95.0),   # 133: left eye inner
        (92.0, 165.0, -95.0),    # 362: right eye inner
    ],
    dtype=np.float64,
)

# Cheek/upper-face patch landmarks for illumination estimation (never masked out)
CHEEK_ILLUM_IDS = (50, 101, 118, 123, 205, 280, 330, 347, 352, 425, 1, 4, 168)

DILATE_K25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
ERODE_K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
DILATE_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
DILATE_K17 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))


def smoothstep_np(abs_yaw: float, tau0: float = 12.0, tau1: float = 40.0) -> float:
    u = max(0.0, min(1.0, (float(abs_yaw) - tau0) / max(1e-6, tau1 - tau0)))
    return u * u * (3.0 - 2.0 * u)


def hull_mask_binary(shape_hw: tuple[int, int], pts: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    if len(pts) < 3:
        return mask
    try:
        hull = ConvexHull(pts)
        poly = np.round(pts[hull.vertices]).astype(np.int32)
        cv2.fillPoly(mask, [poly], 1)
    except Exception:
        poly = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [poly], 1)
    return mask


def solve_rigid_upper_pose(lms_orig_t: np.ndarray, width: int, height: int) -> tuple[float, float, float] | None:
    """7-point rigid upper-face EPnP + iterative refinement -> (yaw, pitch, roll) in degrees."""
    img_pts = np.array([lms_orig_t[idx] for idx in RIGID_UPPER_IDS], dtype=np.float64)
    focal = float(width)
    cam = np.array(
        [(focal, 0.0, width / 2.0), (0.0, focal, height / 2.0), (0.0, 0.0, 1.0)],
        dtype=np.float64,
    )
    dist = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(RIGID_UPPER_MODEL_PTS, img_pts, cam, dist, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        RIGID_UPPER_MODEL_PTS, img_pts, cam, dist,
        rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    rot, _ = cv2.Rodrigues(rvec)
    euler = cv2.decomposeProjectionMatrix(np.hstack((rot, tvec)))[6].reshape(-1)
    return float(euler[1]), float(euler[0]), float(euler[2])


def compute_smoothed_rigid_poses(
    lms_orig: np.ndarray,
    orig_wh: tuple[int, int],
    fallback_yaws: np.ndarray,
    fallback_rolls: np.ndarray,
    smooth_win: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute rigid upper-face (yaws, rolls) across a clip with zero-phase Savitzky-Golay smoothing."""
    T = int(lms_orig.shape[0])
    w, h = int(orig_wh[0]), int(orig_wh[1])
    yaws = np.empty((T,), dtype=np.float64)
    rolls = np.empty((T,), dtype=np.float64)
    for t in range(T):
        res = solve_rigid_upper_pose(lms_orig[t], w, h)
        if res is not None and math.isfinite(res[0]) and abs(res[0]) < 85.0:
            yaws[t], rolls[t] = res[0], res[2]
        else:
            yaws[t] = float(fallback_yaws[t])
            rolls[t] = float(fallback_rolls[t])

    # Sign consistency check against original 6-pt yaw (avoid rare Euler flip)
    if T >= 3:
        corr = np.corrcoef(yaws, fallback_yaws[:T])[0, 1] if np.std(yaws) > 1e-4 and np.std(fallback_yaws[:T]) > 1e-4 else 1.0
        if math.isfinite(corr) and corr < -0.5:
            yaws = -yaws

    win = min(smooth_win, T if T % 2 == 1 else T - 1)
    if win >= 5:
        yaws = savgol_filter(medfilt(yaws, kernel_size=5), window_length=win, polyorder=2, mode="interp")
        rolls = savgol_filter(medfilt(rolls, kernel_size=5), window_length=win, polyorder=2, mode="interp")
    return yaws.astype(np.float32), rolls.astype(np.float32)


def smooth_crop_boxes(crop_boxes: np.ndarray, smooth_win: int = 5) -> np.ndarray:
    """Zero-phase temporal smoothing of (x0, y0, x1, y1, r) preserving valid positive box geometry."""
    T = int(crop_boxes.shape[0])
    win = min(smooth_win, T if T % 2 == 1 else T - 1)
    if win < 5:
        return crop_boxes.copy()
    arr = crop_boxes.astype(np.float64)
    cx = 0.5 * (arr[:, 0] + arr[:, 2])
    cy = 0.5 * (arr[:, 1] + arr[:, 3])
    half_w = 0.5 * (arr[:, 2] - arr[:, 0])
    half_h = 0.5 * (arr[:, 3] - arr[:, 1])
    rad = arr[:, 4]

    cx_s = savgol_filter(cx, window_length=win, polyorder=2, mode="interp")
    cy_s = savgol_filter(cy, window_length=win, polyorder=2, mode="interp")
    hw_s = np.maximum(16.0, savgol_filter(half_w, window_length=win, polyorder=2, mode="interp"))
    hh_s = np.maximum(16.0, savgol_filter(half_h, window_length=win, polyorder=2, mode="interp"))
    rad_s = np.maximum(8.0, savgol_filter(rad, window_length=win, polyorder=2, mode="interp"))

    out = np.empty_like(crop_boxes)
    out[:, 0] = np.rint(cx_s - hw_s).astype(np.int32)
    out[:, 1] = np.rint(cy_s - hh_s).astype(np.int32)
    out[:, 2] = np.rint(cx_s + hw_s).astype(np.int32)
    out[:, 3] = np.rint(cy_s + hh_s).astype(np.int32)
    out[:, 4] = np.rint(rad_s).astype(np.int32)
    return out


def compute_compact_asym_mask_v2(lms_320x416: np.ndarray, shift_px: float = 6.0) -> np.ndarray:
    """Lip-safe + roll-aligned compact asymmetric mask (CPAM v2, target at w=1).
    Guarantees 0.0% lip-landmark leakage while preserving profile jawline silhouette."""
    face_mask = hull_mask_binary((416, 320), lms_320x416)
    face_eroded = cv2.erode(face_mask, ERODE_K9)

    # Eye-line unit tangent vector for roll-aligned shift
    v_eye = (lms_320x416[263] - lms_320x416[33]).astype(np.float64)
    n_eye = float(np.linalg.norm(v_eye))
    if n_eye > 1e-3:
        u_tan = v_eye / n_eye
    else:
        u_tan = np.array([1.0, 0.0], dtype=np.float64)

    # Project facial points onto eye-line around nose tip to identify occluded profile side
    nose = lms_320x416[1].astype(np.float64)
    proj = np.dot(lms_320x416.astype(np.float64) - nose[None, :], u_tan)
    d_left = float(-np.min(proj))
    d_right = float(np.max(proj))
    sign = 1.0 if d_left < d_right else -1.0
    dx = sign * float(shift_px) * float(u_tan[0])
    dy = sign * float(shift_px) * float(u_tan[1])

    M_trans = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    shifted = cv2.warpAffine(
        face_mask, M_trans, (320, 416),
        flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    face_safe = (face_eroded & shifted).astype(np.uint8)
    comp_dil = cv2.dilate(hull_mask_binary((416, 320), lms_320x416[COMPACT_MOUTH_INDEX]), DILATE_K25)
    asym_core = (comp_dil & face_safe).astype(np.uint8)

    # Lip-safety union: guarantees 0% lip landmark clipping even under extreme >45 deg foreshortening
    lip_hull = hull_mask_binary((416, 320), lms_320x416[MOUTH_LIP_INDEX])
    lip_safe = (cv2.dilate(lip_hull, DILATE_K7) & face_mask).astype(np.uint8)
    # Also mark exact rounded lip landmark pixels inside canvas so even boundary pixels are 100% covered
    lip_pts = np.rint(lms_320x416[MOUTH_LIP_INDEX]).astype(np.int32)
    lip_pts[:, 0] = np.clip(lip_pts[:, 0], 0, 319)
    lip_pts[:, 1] = np.clip(lip_pts[:, 1], 0, 415)
    lip_safe[lip_pts[:, 1], lip_pts[:, 0]] = 1

    return (asym_core | lip_safe).astype(np.uint8)


def compute_cpam_mask_v2(
    lms_320x416: np.ndarray,
    abs_yaw: float,
    tau0: float = 12.0,
    tau1: float = 40.0,
) -> np.ndarray:
    """CPAM v2: exact M_orig for |yaw| <= tau0, SDF morph to lip-safe roll-aligned M_asym_v2."""
    w = smoothstep_np(abs_yaw, tau0, tau1)
    m_orig = hull_mask_binary((416, 320), lms_320x416[ALL_MOUTH_INDEX])
    if w <= 1e-6:
        return m_orig
    m_asym = compute_compact_asym_mask_v2(lms_320x416)
    if w >= 1.0 - 1e-6:
        return m_asym
    sdf_orig = cv2.distanceTransform(m_orig, cv2.DIST_L2, 3) - cv2.distanceTransform((1 - m_orig).astype(np.uint8), cv2.DIST_L2, 3)
    sdf_asym = cv2.distanceTransform(m_asym, cv2.DIST_L2, 3) - cv2.distanceTransform((1 - m_asym).astype(np.uint8), cv2.DIST_L2, 3)
    m_blend = ((1.0 - w) * sdf_orig + w * sdf_asym > 0.0).astype(np.uint8)
    # Guarantee 0% lip clipping throughout transition zone too
    lip_pts = np.rint(lms_320x416[MOUTH_LIP_INDEX]).astype(np.int32)
    lip_pts[:, 0] = np.clip(lip_pts[:, 0], 0, 319)
    lip_pts[:, 1] = np.clip(lip_pts[:, 1], 0, 415)
    m_blend[lip_pts[:, 1], lip_pts[:, 0]] = 1
    return m_blend


def extract_ref_mouth_para_v2(
    ref_img_rgb01: np.ndarray,
    lms_ref_320x416: np.ndarray,
    abs_yaw_ref: float,
    abs_yaw_target: float,
    tau0: float = 12.0,
    tau1: float = 40.0,
) -> np.ndarray:
    """Target-coupled PARA: w_{k,t} = min(g(|yaw_t|), g(|yaw_k^ref|)).
    Guarantees exact original [128:384, 32:288] slice whenever target frame is near-frontal."""
    w = min(smoothstep_np(abs_yaw_target, tau0, tau1), smoothstep_np(abs_yaw_ref, tau0, tau1))
    if w <= 1e-6:
        return ref_img_rgb01[128:384, 32:288, :]
    mouth_pts = lms_ref_320x416[MOUTH_LIP_INDEX]
    mx = float(np.mean(mouth_pts[:, 0]))
    my = float(np.mean(mouth_pts[:, 1]))
    cx = int(round((1.0 - w) * 160.0 + w * mx))
    cy = int(round((1.0 - w) * 256.0 + w * my))
    pad = 256
    padded = cv2.copyMakeBorder(ref_img_rgb01, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    x0 = cx + pad - 128
    y0 = cy + pad - 128
    return padded[y0:y0 + 256, x0:x0 + 256, :]


def flip_crop_and_lms(rgb01: np.ndarray, lms_320x416: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontally mirror a 320x416 face crop and its landmarks."""
    flipped_img = np.ascontiguousarray(rgb01[:, ::-1, :])
    flipped_lms = lms_320x416.copy()
    flipped_lms[:, 0] = 319.0 - flipped_lms[:, 0]
    return flipped_img, flipped_lms


def extract_cheek_lab_stats(crops_rgb01: list[np.ndarray], lms_crop: np.ndarray) -> np.ndarray:
    """Compute per-frame (T, 3) mean Lab values inside non-masked cheek/nose anchor neighborhood."""
    T = len(crops_rgb01)
    stats = np.zeros((T, 3), dtype=np.float32)
    for t in range(T):
        u8 = np.clip(np.rint(crops_rgb01[t] * 255.0), 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).astype(np.float32)
        pts = np.rint(lms_crop[t, CHEEK_ILLUM_IDS, :]).astype(np.int32)
        xs = np.clip(pts[:, 0], 4, 315)
        ys = np.clip(pts[:, 1], 4, 411)
        patch_vals = [lab[y - 4:y + 5, x - 4:x + 5, :].reshape(-1, 3) for x, y in zip(xs, ys)]
        stats[t] = np.mean(np.concatenate(patch_vals, axis=0), axis=0)
    return stats


def select_dynamic_refs_sequence(
    signed_yaws: np.ndarray,
    lab_stats: np.ndarray,
    exclude_radius: int = 2,
    lambda_lum: float = 0.5,
    mirror_yaw_thresh: float = 25.0,
    hysteresis_margin: float = 0.15,
    min_spacing: int = 3,
) -> list[list[tuple[int, bool]]]:
    """Select 5 dynamic pose+illumination-matched references per frame t as (ref_idx, mirrored),
    strictly excluding [t - exclude_radius, t + exclude_radius] and applying hysteresis to avoid flicker."""
    T = int(len(signed_yaws))
    # Steady-clip lock: if yaw & brightness are stable throughout the clip (e.g. near-frontal HDTF),
    # lock a single pose-median 6-frame bank (dropping any slot inside [t-2,t+2]) to prevent TDR jitter.
    yaw_span = float(np.max(signed_yaws) - np.min(signed_yaws)) if T > 0 else 0.0
    luma_span = float(np.max(lab_stats[:, 0]) - np.min(lab_stats[:, 0])) if T > 0 else 0.0
    if T >= 15 and yaw_span < 25.0 and luma_span < 20.0:
        med_y = float(np.median(signed_yaws))
        med_lab = np.median(lab_stats, axis=0)
        scored = [
            (abs(float(signed_yaws[r]) - med_y) / 30.0 + lambda_lum * float(np.mean(np.abs(lab_stats[r] - med_lab))) / 255.0, r)
            for r in range(T)
        ]
        scored.sort(key=lambda x: (x[0], x[1]))
        bank6: list[int] = []
        for _, r in scored:
            if all(abs(r - p) >= max(6, T // 12) for p in bank6):
                bank6.append(r)
                if len(bank6) == 6:
                    break
        for _, r in scored:
            if r not in bank6:
                bank6.append(r)
                if len(bank6) == 6:
                    break
        result_steady: list[list[tuple[int, bool]]] = []
        for t in range(T):
            kept = [(r, False) for r in bank6 if abs(r - t) > exclude_radius][:5]
            while len(kept) < 5:
                kept.append(kept[-1] if kept else (0, False))
            result_steady.append(kept)
        return result_steady

    result: list[list[tuple[int, bool]]] = []
    prev_refs: list[tuple[int, bool]] | None = None

    def cand_dist(r_idx: int, mirrored: bool, t: int) -> float:
        r_yaw = -float(signed_yaws[r_idx]) if mirrored else float(signed_yaws[r_idx])
        t_yaw = float(signed_yaws[t])
        d_pose = abs(r_yaw - t_yaw) / 30.0
        d_lab = float(np.mean(np.abs(lab_stats[r_idx] - lab_stats[t]))) / 255.0
        # Slight penalty on mirrored frames when natural same-side frame exists
        m_pen = 0.05 if mirrored else 0.0
        return d_pose + lambda_lum * d_lab + m_pen

    for t in range(T):
        valid_r = [r for r in range(T) if abs(r - t) > exclude_radius]
        if len(valid_r) < 5:
            valid_r = [r for r in range(T) if r != t] or list(range(T))

        min_raw_yaw_diff = min(abs(float(signed_yaws[r]) - float(signed_yaws[t])) for r in valid_r)
        cands: list[tuple[float, int, bool]] = [(cand_dist(r, False, t), r, False) for r in valid_r]
        if min_raw_yaw_diff > mirror_yaw_thresh:
            cands.extend((cand_dist(r, True, t), r, True) for r in valid_r)
        cands.sort(key=lambda x: (x[0], x[1], int(x[2])))

        # Pick 5 diverse candidates
        best: list[tuple[int, bool]] = []
        best_dists: list[float] = []
        for dist_v, r_idx, mir in cands:
            if all(abs(r_idx - pr) >= min_spacing or mir != pm for pr, pm in best):
                best.append((r_idx, mir))
                best_dists.append(dist_v)
                if len(best) == 5:
                    break
        if len(best) < 5:
            for dist_v, r_idx, mir in cands:
                if (r_idx, mir) not in best:
                    best.append((r_idx, mir))
                    best_dists.append(dist_v)
                    if len(best) == 5:
                        break
        while len(best) < 5:
            best.append(best[-1])
            best_dists.append(best_dists[-1])
        best_mean_d = float(np.mean(best_dists))

        # Hysteresis check: retain previous refs if all remain outside exclude window and within margin
        use_prev = False
        if prev_refs is not None:
            if all(abs(pr - t) > exclude_radius for pr, _ in prev_refs):
                prev_mean_d = float(np.mean([cand_dist(pr, pm, t) for pr, pm in prev_refs]))
                if prev_mean_d <= best_mean_d + hysteresis_margin:
                    use_prev = True

        chosen = prev_refs if use_prev else best
        result.append(list(chosen))
        prev_refs = chosen
    return result


def paste_back_crop_local_v2(
    full_bgr: np.ndarray,
    gen_rgb_u8: np.ndarray,
    lms_orig_t: np.ndarray,
    crop_box: np.ndarray,
    pad: int,
    abs_yaw: float,
    tau0: float = 12.0,
    tau1: float = 40.0,
) -> np.ndarray:
    """Full-angle local mouth/jaw-only feathered paste-back (never overwrites eyes, glasses, or nose bridge)."""
    h, w = full_bgr.shape[:2]
    x0, y0, x1, y1, r = [int(v) for v in crop_box]
    cw, ch = x1 - x0, y1 - y0
    padded = cv2.copyMakeBorder(full_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    gen_resized_bgr = cv2.resize(cv2.cvtColor(gen_rgb_u8, cv2.COLOR_RGB2BGR), (cw, ch), interpolation=cv2.INTER_LINEAR)

    lms_crop = np.empty_like(lms_orig_t, dtype=np.float64)
    lms_crop[:, 0] = (lms_orig_t[:, 0] + pad - x0) * (320.0 / float(cw))
    lms_crop[:, 1] = (lms_orig_t[:, 1] + pad - y0) * (416.0 / float(ch))

    m_bin = compute_cpam_mask_v2(lms_crop, abs_yaw, tau0, tau1)
    face_hull = hull_mask_binary((416, 320), lms_crop)
    m_dil = (cv2.dilate(m_bin, DILATE_K17) & face_hull).astype(np.float32)

    gua = max(3, int(r / 2.8))
    k_blur = max(5, (gua // 2) | 1)
    alpha_320 = cv2.GaussianBlur(m_dil, (k_blur, k_blur), 0)
    alpha_gen = cv2.resize(alpha_320, (cw, ch), interpolation=cv2.INTER_LINEAR)[:, :, None]

    orig_patch = padded[y0:y1, x0:x1, :].astype(np.float32)
    blended = orig_patch * (1.0 - alpha_gen) + gen_resized_bgr.astype(np.float32) * alpha_gen
    padded[y0:y1, x0:x1, :] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return padded[pad:pad + h, pad:pad + w, :]
