#!/usr/bin/env python3
"""Quantitative frontend geometry audit (zero training): padding recovery, ref_mouth_crop misalignment, and over-masking."""

import os
import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import mediapipe as mp_lib
import numpy as np
from scipy.spatial import ConvexHull

UPSTREAM_DIR = Path(os.environ.get("IPTALKER_DIR", "third_party/IPTalker"))
if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from utils.crop_radius import compute_crop_radius_mediapipe  # noqa: E402

TZ_SH = timezone(timedelta(hours=8))

LANDMARK_IDS = (1, 152, 33, 263, 61, 291)
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

# Exact upstream landmark groups from inference.py:165-171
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
JAWLINE_SILHOUETTE_INDEX = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def solve_head_pose(landmarks, width: int, height: int):
    image_points = np.array(
        [(landmarks[idx].x * width, landmarks[idx].y * height) for idx in LANDMARK_IDS],
        dtype=np.float64,
    )
    focal_length = float(width)
    camera_matrix = np.array(
        [(focal_length, 0.0, width / 2.0), (0.0, focal_length, height / 2.0), (0.0, 0.0, 1.0)],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        return None
    ok, rvec, tvec = cv2.solvePnP(
        MODEL_POINTS, image_points, camera_matrix, distortion,
        rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    euler = cv2.decomposeProjectionMatrix(np.hstack((rotation, tvec)))[6].reshape(-1)
    return float(euler[1])


def box_iou(b1, b2) -> float:
    x0 = max(b1[0], b2[0])
    y0 = max(b1[1], b2[1])
    x1 = min(b1[2], b2[2])
    y1 = min(b1[3], b2[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    denom = a1 + a2 - inter
    return float(inter / denom) if denom > 0 else 0.0


def hull_mask(shape_hw: tuple, pts: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    if len(pts) < 3:
        return mask
    hull = ConvexHull(pts)
    poly = pts[hull.vertices].astype(np.int32)
    cv2.fillPoly(mask, [poly], 1)
    return mask


def yaw_bucket(abs_yaw: float) -> str:
    if abs_yaw > 45.0:
        return "gt_45"
    if abs_yaw > 30.0:
        return "30_45"
    if abs_yaw > 15.0:
        return "15_30"
    return "le_15"


def audit_clip(task: tuple) -> dict:
    subset_name, video_path_str, clip_id = task
    cap = cv2.VideoCapture(video_path_str)
    if not cap.isOpened():
        return {"subset": subset_name, "clip_id": clip_id, "error": "VideoCapture failed", "frames": []}
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    stride = max(1, int(round(fps / 5.0)))
    max_raw = int(round(fps * 15.0))
    max_samples = 75

    frame_records = []
    raw_idx = 0
    sampled = 0
    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    erode_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    face_mesh = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=2,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    try:
        while raw_idx < max_raw and sampled < max_samples:
            ok, frame = cap.read()
            if not ok:
                break
            if raw_idx % stride != 0:
                raw_idx += 1
                continue
            raw_idx += 1
            sampled += 1
            h, w = frame.shape[:2]
            res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            faces = res.multi_face_landmarks or []
            if len(faces) != 1:
                continue
            lms = faces[0].landmark
            yaw = solve_head_pose(lms, w, h)
            if yaw is None or not math.isfinite(yaw):
                continue

            pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32).astype(np.int32)
            clip5_raw = np.repeat(pts[None, ...], 5, axis=0)
            ok_raw, _ = compute_crop_radius_mediapipe((w, h), clip5_raw, random_scale=1.05)

            pad = int(round(0.35 * max(h, w)))
            pts_pad = pts + pad
            clip5_pad = np.repeat(pts_pad[None, ...], 5, axis=0)
            w_pad, h_pad = w + 2 * pad, h + 2 * pad
            ok_pad, crop_r = compute_crop_radius_mediapipe((w_pad, h_pad), clip5_pad, random_scale=1.05)

            rec = {
                "abs_yaw": abs(yaw),
                "bucket": yaw_bucket(abs(yaw)),
                "ok_raw": bool(ok_raw),
                "ok_pad": bool(ok_pad),
            }

            if ok_pad and crop_r and crop_r > 0:
                r_1_4 = crop_r // 4
                cx, cy = int(pts_pad[2, 0]), int(pts_pad[5, 1])
                x0 = cx - crop_r - r_1_4
                x1 = cx + crop_r + r_1_4
                y0 = cy - crop_r
                y1 = cy + crop_r * 2 + r_1_4
                cw, ch = float(x1 - x0), float(y1 - y0)
                if cw > 0 and ch > 0:
                    mapped = np.empty((len(pts_pad), 2), dtype=np.float64)
                    mapped[:, 0] = (pts_pad[:, 0] - x0) * (320.0 / cw)
                    mapped[:, 1] = (pts_pad[:, 1] - y0) * (416.0 / ch)

                    mouth_pts = mapped[MOUTH_LIP_INDEX]
                    mx = float(np.mean(mouth_pts[:, 0]))
                    my = float(np.mean(mouth_pts[:, 1]))
                    dx = abs(mx - 160.0)
                    dy = abs(my - 256.0)
                    hard_box = (32.0, 128.0, 288.0, 384.0)
                    centered_box = (mx - 128.0, my - 128.0, mx + 128.0, my + 128.0)
                    iou = box_iou(hard_box, centered_box)
                    margins = np.minimum.reduce([
                        mouth_pts[:, 0] - 32.0,
                        288.0 - mouth_pts[:, 0],
                        mouth_pts[:, 1] - 128.0,
                        384.0 - mouth_pts[:, 1],
                    ])
                    near_or_out = bool(np.min(margins) < 20.0)

                    # Over-masking in 320x416
                    face_mask = hull_mask((416, 320), mapped)
                    orig_mask = hull_mask((416, 320), mapped[ALL_MOUTH_INDEX])
                    comp_core = hull_mask((416, 320), mapped[COMPACT_MOUTH_INDEX])
                    comp_dil = cv2.dilate(comp_core, dilate_k)
                    face_eroded = cv2.erode(face_mask, erode_k)
                    comp_mask = comp_dil & face_eroded

                    face_area = float(np.sum(face_mask))
                    orig_frac = float(np.sum(orig_mask & face_mask)) / face_area if face_area > 0 else 0.0
                    comp_frac = float(np.sum(comp_mask & face_mask)) / face_area if face_area > 0 else 0.0

                    jaw_pts = np.round(mapped[JAWLINE_SILHOUETTE_INDEX]).astype(np.int32)
                    orig_jaw_erased = 0
                    comp_jaw_erased = 0
                    for jx, jy in jaw_pts:
                        if 0 <= jx < 320 and 0 <= jy < 416:
                            if orig_mask[jy, jx] > 0:
                                orig_jaw_erased += 1
                            if comp_mask[jy, jx] > 0:
                                comp_jaw_erased += 1
                    njaw = len(jaw_pts)

                    rec.update({
                        "dx": dx,
                        "dy": dy,
                        "iou": iou,
                        "near_or_out": near_or_out,
                        "orig_mask_face_frac": orig_frac,
                        "compact_mask_face_frac": comp_frac,
                        "orig_jaw_erased_frac": orig_jaw_erased / njaw,
                        "compact_jaw_erased_frac": comp_jaw_erased / njaw,
                    })
            frame_records.append(rec)
    finally:
        face_mesh.close()
        cap.release()
    return {"subset": subset_name, "clip_id": clip_id, "error": "", "frames": frame_records}


def agg_frames(frames: list) -> dict:
    if not frames:
        return {"frames": 0}
    n = len(frames)
    raw_pass = sum(1 for f in frames if f["ok_raw"])
    pad_pass = sum(1 for f in frames if f["ok_pad"])
    geom = [f for f in frames if "dx" in f]
    out = {
        "frames": n,
        "raw_crop_pass_rate": round(raw_pass / n, 4),
        "padded_crop_pass_rate": round(pad_pass / n, 4),
    }
    if geom:
        dxs = np.array([f["dx"] for f in geom])
        dys = np.array([f["dy"] for f in geom])
        ious = np.array([f["iou"] for f in geom])
        near = sum(1 for f in geom if f["near_or_out"])
        omf = np.array([f["orig_mask_face_frac"] for f in geom])
        cmf = np.array([f["compact_mask_face_frac"] for f in geom])
        oje = np.array([f["orig_jaw_erased_frac"] for f in geom])
        cje = np.array([f["compact_jaw_erased_frac"] for f in geom])
        out.update({
            "geom_frames": len(geom),
            "dx_mean": round(float(np.mean(dxs)), 2),
            "dx_p90": round(float(np.percentile(dxs, 90)), 2),
            "dy_mean": round(float(np.mean(dys)), 2),
            "dy_p90": round(float(np.percentile(dys, 90)), 2),
            "mouth_box_iou_mean": round(float(np.mean(ious)), 4),
            "mouth_near_or_out_rate": round(near / len(geom), 4),
            "orig_mask_face_frac_mean": round(float(np.mean(omf)), 4),
            "compact_mask_face_frac_mean": round(float(np.mean(cmf)), 4),
            "orig_jaw_erased_frac_mean": round(float(np.mean(oje)), 4),
            "compact_jaw_erased_frac_mean": round(float(np.mean(cje)), 4),
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=Path, default=Path("manifests/splits_v1.json"))
    parser.add_argument("--celebv-videos", type=Path, default=Path("datasets/celebvhq_2k/videos"))
    parser.add_argument("--hdtf-dir", type=Path, default=Path("datasets/hdtf_30"))
    parser.add_argument("--output", type=Path, default=Path("runs/EXP-20261124-02/results/frontend_audit.json"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    sp = json.loads(args.splits.read_text(encoding="utf-8"))
    tasks = []
    for c in sp["splits"]["val"]["clips"]:
        tasks.append(("celebvhq_val", str(args.celebv_videos / c["filename"]), c["clip_id"]))
    for h in sp["hdtf_control_clips"]:
        if h["qualified"]:
            tasks.append(("hdtf_qualified", str(args.hdtf_dir / h["filename"]), h["clip_id"]))

    print(f"[{now_iso()}] Auditing {len(tasks)} clips...", flush=True)
    results = []
    with mp.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(audit_clip, tasks, chunksize=4):
            results.append(res)

    celebv_frames = [f for r in results if r["subset"] == "celebvhq_val" for f in r["frames"]]
    hdtf_frames = [f for r in results if r["subset"] == "hdtf_qualified" for f in r["frames"]]

    by_bucket = {}
    for b in ("le_15", "15_30", "30_45", "gt_45"):
        by_bucket[b] = agg_frames([f for f in celebv_frames if f["bucket"] == b])

    payload = {
        "experiment": "EXP-20261124-02",
        "generated_at": now_iso(),
        "elapsed_seconds": round(time.time() - t0, 3),
        "celebvhq_val_clips": sum(1 for r in results if r["subset"] == "celebvhq_val"),
        "hdtf_qualified_clips": sum(1 for r in results if r["subset"] == "hdtf_qualified"),
        "celebvhq_val_overall": agg_frames(celebv_frames),
        "celebvhq_val_by_yaw_bucket": by_bucket,
        "hdtf_qualified_overall": agg_frames(hdtf_frames),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

