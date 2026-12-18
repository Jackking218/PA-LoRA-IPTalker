#!/usr/bin/env python3
"""EXP-20261213-01 Stage 0: Full corpus data audit, active-speech train cleaning,
diagnostic stratification tags, and cross-audio dubbing manifest construction."""

from __future__ import annotations

import os
import argparse
import gc
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal
from scipy.io import wavfile

KDTALKER_ROOT = Path(os.environ.get("INSIGHTFACE_REPO", "third_party/insightface_repo"))
SYNCNET_VENDOR = Path(os.environ.get("SYNCNET_VENDOR_DIR", "third_party/syncnet_v2"))
for _p in (KDTALKER_ROOT, SYNCNET_VENDOR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from SyncNetModel import S as SyncNetS  # noqa: E402
import python_speech_features  # noqa: E402
from src.utils.dependencies.insightface.app import FaceAnalysis  # noqa: E402

TZ_SH = timezone(timedelta(hours=8))

INNER_TOP_IDX = 13
INNER_BOTTOM_IDX = 14
LEFT_CORNER_IDX = 61
RIGHT_CORNER_IDX = 291
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_mouth_opening_arr(lms_xy: np.ndarray) -> np.ndarray:
    """Exact same opening metric as eval_b1_lmd_sync_stats.py, vectorized over (T, 478, 2)."""
    p_top = lms_xy[:, INNER_TOP_IDX, :].astype(np.float64)
    p_bot = lms_xy[:, INNER_BOTTOM_IDX, :].astype(np.float64)
    p_lc = lms_xy[:, LEFT_CORNER_IDX, :].astype(np.float64)
    p_rc = lms_xy[:, RIGHT_CORNER_IDX, :].astype(np.float64)
    p_le = lms_xy[:, LEFT_EYE_OUTER, :].astype(np.float64)
    p_re = lms_xy[:, RIGHT_EYE_OUTER, :].astype(np.float64)

    mouth_vec = p_rc - p_lc
    mouth_w = np.linalg.norm(mouth_vec, axis=1)
    eye_w = np.linalg.norm(p_re - p_le, axis=1)
    scale = np.maximum(np.maximum(eye_w, mouth_w), 1e-6)

    out = np.zeros((lms_xy.shape[0],), dtype=np.float64)
    valid_mw = mouth_w > 1e-6
    if np.any(valid_mw):
        unit_tan = mouth_vec[valid_mw] / mouth_w[valid_mw, None]
        normal = np.stack([-unit_tan[:, 1], unit_tan[:, 0]], axis=1)
        open_dist = np.abs(np.sum((p_bot[valid_mw] - p_top[valid_mw]) * normal, axis=1))
        out[valid_mw] = open_dist / scale[valid_mw]
    if np.any(~valid_mw):
        open_dist = np.linalg.norm(p_bot[~valid_mw] - p_top[~valid_mw], axis=1)
        out[~valid_mw] = open_dist / scale[~valid_mw]
    return out


def read_gt_frames_bgr(cdir: Path, usable_t: int) -> list[np.ndarray]:
    ff_dir = cdir / "frames_full"
    if ff_dir.is_dir() and (ff_dir / "000000.jpg").exists():
        frames = []
        for t in range(usable_t):
            im = cv2.imread(str(ff_dir / f"{t:06d}.jpg"))
            if im is None:
                break
            frames.append(im)
        if len(frames) == usable_t:
            return frames
    mp4 = cdir / "video_25fps.mp4"
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open GT frames or video in {cdir}")
    frames = []
    while len(frames) < usable_t:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if len(frames) < usable_t:
        raise RuntimeError(f"Short video in {cdir}: got {len(frames)}, expected {usable_t}")
    return frames


def compute_face_brightness(cdir: Path, frames_bgr: list[np.ndarray] | None, crop_boxes: np.ndarray, pad: int, usable_t: int) -> float:
    """Mean grayscale brightness inside face crop across up to 24 uniformly sampled frames."""
    sample_idx = np.linspace(0, usable_t - 1, min(24, usable_t), dtype=int).tolist()
    fc_dir = cdir / "face_crops"
    vals = []
    if fc_dir.is_dir() and (fc_dir / "000000.jpg").exists():
        for t in sample_idx:
            im = cv2.imread(str(fc_dir / f"{t:06d}.jpg"), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                vals.append(float(np.mean(im)))
        if vals:
            return float(np.mean(vals))
    if frames_bgr is None:
        frames_bgr = read_gt_frames_bgr(cdir, usable_t)
    for t in sample_idx:
        fr = frames_bgr[t]
        x0, y0, x1, y1, _ = [int(v) for v in crop_boxes[t]]
        padded = cv2.copyMakeBorder(fr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        patch = padded[max(0, y0):min(padded.shape[0], y1), max(0, x0):min(padded.shape[1], x1)]
        if patch.size == 0:
            patch = fr
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        vals.append(float(np.mean(gray)))
    return float(np.mean(vals)) if vals else float("nan")


def detect_boxes_det10g(det_model, frames_bgr: list[np.ndarray], lms_orig: np.ndarray, step: int = 2) -> np.ndarray:
    T = len(frames_bgr)
    boxes = np.full((T, 4), np.nan, dtype=np.float64)
    sampled = list(range(0, T, step))
    if (T - 1) not in sampled:
        sampled.append(T - 1)
    for t in sampled:
        bboxes, _ = det_model.detect(frames_bgr[t], max_num=0, metric="default")
        if bboxes is not None and len(bboxes) > 0:
            best_i = int(np.argmax(bboxes[:, 4]))
            boxes[t] = bboxes[best_i, :4]
    good = np.isfinite(boxes).all(axis=1)
    if good.any():
        idx_all = np.arange(T)
        idx_good = np.flatnonzero(good)
        for k in range(4):
            boxes[:, k] = np.interp(idx_all, idx_good, boxes[idx_good, k])
    else:
        for t in range(T):
            pts = lms_orig[t]
            boxes[t] = [float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))]
    return boxes


def extract_syncnet_crops(frames_bgr: list[np.ndarray], boxes: np.ndarray) -> np.ndarray:
    T = len(frames_bgr)
    sizes = signal.medfilt(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2.0, 13)
    xs = signal.medfilt((boxes[:, 0] + boxes[:, 2]) / 2.0, 13)
    ys = signal.medfilt((boxes[:, 1] + boxes[:, 3]) / 2.0, 13)
    out = []
    for i in range(T):
        bs = max(8.0, float(sizes[i]))
        pad = int(bs * 1.8)
        img = np.pad(frames_bgr[i], ((pad, pad), (pad, pad), (0, 0)), "constant", constant_values=110)
        cx, cy = xs[i] + pad, ys[i] + pad
        y0 = max(0, int(cy - bs))
        y1 = min(img.shape[0], int(cy + bs * 1.8))
        x0 = max(0, int(cx - bs * 1.4))
        x1 = min(img.shape[1], int(cx + bs * 1.4))
        face = img[y0:y1, x0:x1]
        if face.size == 0:
            face = frames_bgr[i]
        out.append(cv2.resize(face, (224, 224)))
    return np.stack(out)


def compute_syncnet_v2(sync_model, frames_bgr: list[np.ndarray], boxes: np.ndarray, wav_path: Path, device: str) -> dict:
    sr, audio = wavfile.read(str(wav_path))
    if sr != 16000 or audio.ndim != 1:
        raise ValueError(f"Expected 16kHz mono wav, got sr={sr}, shape={audio.shape}")
    if audio.dtype != np.int16:
        audio = np.clip(np.rint(audio * 32767.0), -32768, 32767).astype(np.int16)

    mfcc = python_speech_features.mfcc(audio, sr).T.astype(np.float32)
    last = min(len(frames_bgr), len(audio) // 640) - 5
    vshift = 15
    if last <= 2 * vshift or mfcc.shape[1] < (last - 1) * 4 + 20:
        return {"lse_c": None, "lse_d": None, "sync_d0": None, "sync_offset": None, "sync_valid": False}

    crops_224 = extract_syncnet_crops(frames_bgr, boxes)
    vf, af = [], []
    bs = 16
    with torch.no_grad():
        for i in range(0, last, bs):
            starts = range(i, min(last, i + bs))
            vb = np.stack([crops_224[k:k + 5].transpose(3, 0, 1, 2) for k in starts])
            ab = np.stack([mfcc[:, k * 4:k * 4 + 20] for k in starts])[:, None]
            vf.append(sync_model.forward_lip(torch.from_numpy(vb).float().to(device)).cpu())
            af.append(sync_model.forward_aud(torch.from_numpy(ab).float().to(device)).cpu())
    visual = torch.cat(vf, dim=0)
    acoustic = torch.cat(af, dim=0)
    padded = F.pad(acoustic, (0, 0, vshift, vshift))
    mdist = torch.stack([F.pairwise_distance(visual, padded[k:k + len(acoustic)]).mean() for k in range(2 * vshift + 1)])
    idx = int(mdist.argmin())
    lse_d = float(mdist[idx].item())
    lse_c = float((mdist.median() - mdist[idx]).item())
    d0 = float(mdist[vshift].item())
    offset = int(vshift - idx)
    return {
        "lse_c": round(lse_c, 4),
        "lse_d": round(lse_d, 4),
        "sync_d0": round(d0, 4),
        "sync_offset": offset,
        "sync_valid": True,
    }


def load_cached_gt_sync(paths: list[Path]) -> dict[str, dict]:
    cached = {}
    for p in paths:
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        for r in obj.get("per_clip", []):
            cid = r["clip_id"]
            if r.get("sync_valid"):
                cached[cid] = {
                    "lse_c": round(float(r["lse_c"]), 4) if r.get("lse_c") is not None and math.isfinite(r["lse_c"]) else None,
                    "lse_d": round(float(r["lse_d"]), 4) if r.get("lse_d") is not None and math.isfinite(r["lse_d"]) else None,
                    "sync_d0": round(float(r["sync_d0"]), 4) if r.get("sync_d0") is not None and math.isfinite(r["sync_d0"]) else None,
                    "sync_offset": r.get("sync_offset"),
                    "sync_valid": True,
                    "sync_source": p.name,
                }
            else:
                cached[cid] = {
                    "lse_c": None,
                    "lse_d": None,
                    "sync_d0": None,
                    "sync_offset": None,
                    "sync_valid": False,
                    "sync_source": p.name,
                }
    return cached


def audit_split(
    split_name: str,
    items: list[dict],
    cached_sync: dict[str, dict],
    det_model,
    sync_model,
    device: str,
    cache_path: Path,
) -> list[dict]:
    if cache_path.exists():
        existing = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(existing) == len(items):
            print(f"[{now_iso()}] Reusing cached audit for {split_name} ({len(existing)} clips): {cache_path}", flush=True)
            return existing

    t0 = time.time()
    rows = []
    computed_sync = 0
    reused_sync = 0
    for idx, item in enumerate(items):
        cid = item["clip_id"]
        cdir = Path(item["clip_dir"])
        meta = np.load(cdir / "meta.npz")
        ds = np.load(Path(item["ds_npy_path"]))
        lms_orig = meta["lms_orig"]
        yaws = meta["yaws"].astype(np.float64)
        rolls = meta["rolls"].astype(np.float64)
        crop_boxes = meta["crop_boxes"]
        pad = int(meta["pad"])
        usable_t = min(int(lms_orig.shape[0]), int(ds.shape[0]), int(yaws.shape[0]))
        lms_u = lms_orig[:usable_t]
        yaws_u = yaws[:usable_t]
        rolls_u = rolls[:usable_t]
        ds_u = ds[:usable_t]

        opens = normalized_mouth_opening_arr(lms_u)
        open_mean = float(np.mean(opens))
        open_std = float(np.std(opens))
        open_p90 = float(np.percentile(opens, 90))
        open_max = float(np.max(opens))

        ds_blank_rate = float(np.mean(np.argmax(ds_u, axis=-1) == 28))

        abs_yaws = np.abs(yaws_u)
        yaw_min_abs = float(np.min(abs_yaws))
        yaw_max_abs = float(np.max(abs_yaws))
        yaw_p90_abs = float(np.percentile(abs_yaws, 90))
        yaw_signed_min = float(np.min(yaws_u))
        yaw_signed_max = float(np.max(yaws_u))
        roll_p90_abs = float(np.percentile(np.abs(rolls_u), 90))

        frames_bgr = None
        if cid in cached_sync:
            sync_info = dict(cached_sync[cid])
            reused_sync += 1
        else:
            frames_bgr = read_gt_frames_bgr(cdir, usable_t)
            boxes = detect_boxes_det10g(det_model, frames_bgr, lms_u, step=2)
            sync_info = compute_syncnet_v2(sync_model, frames_bgr, boxes, Path(item["wav_path"]), device=device)
            sync_info["sync_source"] = "computed_stage0"
            computed_sync += 1

        face_brightness = compute_face_brightness(cdir, frames_bgr, crop_boxes, pad, usable_t)

        lse_c = sync_info["lse_c"]
        active_speech = bool(sync_info["sync_valid"] and lse_c is not None and lse_c >= 3.0)
        low_light = bool(math.isfinite(face_brightness) and face_brightness < 55.0)
        dynamic_turn = bool(yaw_min_abs < 12.0 and yaw_max_abs > 30.0)
        cross_zero_swing = bool(yaw_signed_min < -15.0 and yaw_signed_max > 15.0)

        row = {
            **item,
            "audit_split": split_name,
            "usable_t": usable_t,
            "open_mean": round(open_mean, 5),
            "open_std": round(open_std, 5),
            "open_p90": round(open_p90, 5),
            "open_max": round(open_max, 5),
            "ds_blank_rate": round(ds_blank_rate, 5),
            "face_brightness": round(face_brightness, 3),
            "yaw_min_abs": round(yaw_min_abs, 3),
            "yaw_max_abs": round(yaw_max_abs, 3),
            "yaw_p90_abs": round(yaw_p90_abs, 3),
            "yaw_signed_min": round(yaw_signed_min, 3),
            "yaw_signed_max": round(yaw_signed_max, 3),
            "roll_p90_abs": round(roll_p90_abs, 3),
            "gt_real_lse_c": lse_c,
            "gt_real_lse_d": sync_info["lse_d"],
            "gt_real_sync_d0": sync_info["sync_d0"],
            "gt_real_sync_offset": sync_info["sync_offset"],
            "gt_real_sync_valid": bool(sync_info["sync_valid"]),
            "sync_source": sync_info["sync_source"],
            "tags": {
                "active_speech": active_speech,
                "low_light": low_light,
                "dynamic_turn": dynamic_turn,
                "cross_zero_swing": cross_zero_swing,
            },
        }
        rows.append(row)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
            print(
                f"[{now_iso()}] [{split_name}] {idx + 1}/{len(items)} done "
                f"(computed={computed_sync}, reused={reused_sync}, elapsed={time.time() - t0:.1f}s)",
                flush=True,
            )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def summarize_strata(rows: list[dict]) -> dict:
    buckets = Counter(r["angle_bucket_p90"] for r in rows)
    return {
        "total": len(rows),
        "unique_ytids": len({r["ytb_id"] for r in rows}),
        "by_bucket": dict(sorted(buckets.items())),
        "active_speech_ge3": sum(1 for r in rows if r["tags"]["active_speech"]),
        "low_light_lt55": sum(1 for r in rows if r["tags"]["low_light"]),
        "dynamic_turn": sum(1 for r in rows if r["tags"]["dynamic_turn"]),
        "cross_zero_swing": sum(1 for r in rows if r["tags"]["cross_zero_swing"]),
        "ds_blank_gt90": sum(1 for r in rows if r["ds_blank_rate"] > 0.90),
        "ds_blank_gt85": sum(1 for r in rows if r["ds_blank_rate"] > 0.85),
        "open_std_lt002": sum(1 for r in rows if r["open_std"] < 0.02),
        "sync_valid": sum(1 for r in rows if r["gt_real_sync_valid"]),
        "lse_c_ge2": sum(1 for r in rows if r["gt_real_sync_valid"] and r["gt_real_lse_c"] is not None and r["gt_real_lse_c"] >= 2.0),
    }


def build_cross_audio_40(test_rows: list[dict], gt45_ext_rows: list[dict], seed: int = 20261213) -> dict:
    """Build deterministic 40-clip multi-pose cross-audio dubbing manifest (24 gt_45_60 + 16 test 30_45)
    paired with clean HDTF speech tracks (zero identity overlap, usable_t >= 75)."""
    rng = random.Random(seed)

    # Target pool 1: gt_45_60 (12 from test_ok + 48 from gt45_ext)
    gt45_all = [r for r in test_rows if r["angle_bucket_p90"] == "gt_45"] + list(gt45_ext_rows)
    gt45_cand = [r for r in gt45_all if r["usable_t"] >= 75]
    # Maximize distinct ytids, prefer diverse yaw angles and good detection
    gt45_cand.sort(key=lambda r: (-int(r["tags"]["active_speech"]), -r["usable_t"], r["clip_id"]))
    picked_gt45 = []
    used_ytids = set()
    for r in gt45_cand:
        if len(picked_gt45) >= 24:
            break
        if r["ytb_id"] in used_ytids:
            continue
        picked_gt45.append(r)
        used_ytids.add(r["ytb_id"])
    if len(picked_gt45) < 24:
        for r in gt45_cand:
            if len(picked_gt45) >= 24:
                break
            if r["clip_id"] not in {x["clip_id"] for x in picked_gt45}:
                picked_gt45.append(r)

    # Target pool 2: test_ok 30_45
    t30_cand = [r for r in test_rows if r["angle_bucket_p90"] == "30_45" and r["usable_t"] >= 75]
    t30_cand.sort(key=lambda r: (-int(r["tags"]["active_speech"]), -int(r["tags"]["dynamic_turn"]), -r["usable_t"], r["clip_id"]))
    picked_30_45 = []
    for r in t30_cand:
        if len(picked_30_45) >= 16:
            break
        if r["ytb_id"] in used_ytids:
            continue
        picked_30_45.append(r)
        used_ytids.add(r["ytb_id"])
    if len(picked_30_45) < 16:
        for r in t30_cand:
            if len(picked_30_45) >= 16:
                break
            if r["clip_id"] not in {x["clip_id"] for x in picked_30_45}:
                picked_30_45.append(r)

    targets = picked_gt45 + picked_30_45
    assert len(targets) == 40, f"Expected 40 targets, got {len(targets)}"

    # Clean driving audio pool: HDTF clips in test_rows (all 30 HDTF speakers have clean English speech)
    hdtf_audio = [
        r for r in test_rows
        if r["source"] == "hdtf"
        and r["usable_t"] >= 100
        and r["gt_real_sync_valid"]
        and (r["gt_real_lse_c"] or 0.0) >= 5.0
        and r["ds_blank_rate"] <= 0.70
    ]
    hdtf_audio.sort(key=lambda r: (-(r["gt_real_lse_c"] or 0.0), r["ds_blank_rate"], r["clip_id"]))
    if len(hdtf_audio) < 10:
        raise RuntimeError(f"Insufficient clean HDTF audio sources: {len(hdtf_audio)}")

    # Deterministic round-robin assignment after shuffling audio order with fixed seed
    audio_pool = list(hdtf_audio)
    rng.shuffle(audio_pool)

    pairs = []
    for i, tgt in enumerate(targets):
        aud = audio_pool[i % len(audio_pool)]
        assert tgt["ytb_id"] != aud["ytb_id"] and tgt["clip_id"] != aud["clip_id"]
        pair_t = min(int(tgt["usable_t"]), int(aud["usable_t"]))
        pairs.append({
            "pair_id": f"CA{i + 1:02d}_{tgt['clip_id']}",
            "target_clip_id": tgt["clip_id"],
            "target_ytb_id": tgt["ytb_id"],
            "target_bucket": tgt["angle_bucket_p90"],
            "target_split": tgt["audit_split"],
            "target_clip_dir": tgt["clip_dir"],
            "target_p90_abs_yaw": tgt["yaw_p90_abs"],
            "target_low_light": tgt["tags"]["low_light"],
            "target_dynamic_turn": tgt["tags"]["dynamic_turn"],
            "audio_clip_id": aud["clip_id"],
            "audio_ytb_id": aud["ytb_id"],
            "audio_wav_path": aud["wav_path"],
            "audio_ds_npy_path": aud["ds_npy_path"],
            "audio_gt_lse_c": aud["gt_real_lse_c"],
            "audio_ds_blank_rate": aud["ds_blank_rate"],
            "usable_t": pair_t,
        })

    return {
        "experiment": "EXP-20261213-01",
        "generated_at": now_iso(),
        "seed": seed,
        "summary": {
            "total_pairs": len(pairs),
            "gt_45_pairs": sum(1 for p in pairs if p["target_bucket"] == "gt_45"),
            "30_45_pairs": sum(1 for p in pairs if p["target_bucket"] == "30_45"),
            "unique_target_ytids": len({p["target_ytb_id"] for p in pairs}),
            "unique_audio_speakers": len({p["audio_clip_id"] for p in pairs}),
            "min_usable_t": min(p["usable_t"] for p in pairs),
            "mean_audio_lse_c": round(float(np.mean([p["audio_gt_lse_c"] for p in pairs])), 4),
            "zero_identity_overlap": all(p["target_ytb_id"] != p["audio_ytb_id"] for p in pairs),
        },
        "pairs": pairs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-manifest", type=Path, default=Path("data/full_manifest_v1.json"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/test_manifest_v1.json"))
    parser.add_argument("--gt45-ext-manifest", type=Path, default=Path("manifests/gt45_ext_manifest_v1.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/EXP-20261213-01/results"))
    parser.add_argument("--syncnet-model", type=Path, default=Path(os.environ.get("SYNCNET_V2_MODEL", "third_party/syncnet_v2/syncnet_v2.model")))
    parser.add_argument("--insightface-root", type=Path, default=Path(os.environ.get("INSIGHTFACE_ROOT", "third_party/insightface")))
    parser.add_argument("--open-std-min", type=float, default=0.02)
    parser.add_argument("--ds-blank-max", type=float, default=0.85)
    parser.add_argument("--lse-c-min", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20261213)
    args = parser.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "audit_cache"

    full_man = json.loads(args.full_manifest.read_text(encoding="utf-8"))
    test_man = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    gt45_ext_man = json.loads(args.gt45_ext_manifest.read_text(encoding="utf-8"))

    train_items = full_man["train_ok"]
    val_items = full_man["val_ok"]
    test_items = test_man["test_ok"]
    gt45_ext_items = gt45_ext_man["test_ok"]

    # Strict zero-leakage check upfront
    yt_train = {r["ytb_id"] for r in train_items}
    yt_val = {r["ytb_id"] for r in val_items if r["source"] == "celebvhq"}
    yt_test = {r["ytb_id"] for r in test_items if r["source"] == "celebvhq"}
    yt_ext = {r["ytb_id"] for r in gt45_ext_items}
    yt_hdtf_train = {r["ytb_id"] for r in train_items if r["source"] == "hdtf"}

    leak_report = {
        "train_x_val": len(yt_train & yt_val),
        "train_x_test": len(yt_train & yt_test),
        "train_x_gt45_ext": len(yt_train & yt_ext),
        "val_x_test": len(yt_val & yt_test),
        "val_x_gt45_ext": len(yt_val & yt_ext),
        "test_x_gt45_ext": len(yt_test & yt_ext),
        "hdtf_in_train": len(yt_hdtf_train),
    }
    print(f"[{now_iso()}] Zero-leakage check: {leak_report}", flush=True)
    assert all(v == 0 for v in leak_report.values()), f"LEAKAGE DETECTED: {leak_report}"

    cached_sync = load_cached_gt_sync([
        Path("runs/EXP-20261127-01/results/eval_cache/external_gt_real.json"),
        Path("runs/EXP-20261128-01/results/eval_cache/external_gt_real.json"),
    ])
    print(f"[{now_iso()}] Loaded {len(cached_sync)} cached GT SyncNet v2 records", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{now_iso()}] Initializing InsightFace det10g + SyncNet v2 on {device}", flush=True)
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(args.insightface_root),
        allowed_modules=["detection"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_thresh=0.4, det_size=(320, 320))
    det_model = app.models["detection"]

    sync_model = SyncNetS(num_layers_in_fc_layers=1024).to(device).eval()
    sync_state = torch.load(str(args.syncnet_model), map_location="cpu", weights_only=True)
    sync_model.load_state_dict(sync_state, strict=True)

    train_rows = audit_split("train_ok", train_items, cached_sync, det_model, sync_model, device, cache_dir / "audit_train_ok.json")
    val_rows = audit_split("val_ok", val_items, cached_sync, det_model, sync_model, device, cache_dir / "audit_val_ok.json")
    test_rows = audit_split("test_ok", test_items, cached_sync, det_model, sync_model, device, cache_dir / "audit_test_ok.json")
    gt45_ext_rows = audit_split("gt45_ext", gt45_ext_items, cached_sync, det_model, sync_model, device, cache_dir / "audit_gt45_ext.json")

    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device == "cuda" else 0.0
    del app, sync_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # Cleaning sensitivity grid on train_ok
    grid = {}
    for lse_th in (0.0, 1.5, 2.0, 2.5, 3.0):
        kept = [
            r for r in train_rows
            if r["open_std"] >= args.open_std_min
            and r["ds_blank_rate"] <= args.ds_blank_max
            and (lse_th <= 0.0 or (r["gt_real_sync_valid"] and r["gt_real_lse_c"] is not None and r["gt_real_lse_c"] >= lse_th))
        ]
        grid[f"std>={args.open_std_min}_blk<={args.ds_blank_max}_lsec>={lse_th}"] = {
            "total": len(kept),
            "unique_ytids": len({r["ytb_id"] for r in kept}),
            "by_bucket": dict(sorted(Counter(r["angle_bucket_p90"] for r in kept).items())),
        }

    # Primary clean train split
    train_clean = [
        r for r in train_rows
        if r["open_std"] >= args.open_std_min
        and r["ds_blank_rate"] <= args.ds_blank_max
        and r["gt_real_sync_valid"]
        and r["gt_real_lse_c"] is not None
        and r["gt_real_lse_c"] >= args.lse_c_min
    ]
    gt45_clean_count = sum(1 for r in train_clean if r["angle_bucket_p90"] == "gt_45")
    g0_needs_stage0b = gt45_clean_count < 40

    train_clean_manifest = {
        "experiment": "EXP-20261213-01",
        "generated_at": now_iso(),
        "criteria": {
            "open_std_min": args.open_std_min,
            "ds_blank_max": args.ds_blank_max,
            "lse_c_min": args.lse_c_min,
            "sync_valid_required": True,
        },
        "leakage_check": leak_report,
        "gate_g0": {
            "zero_leakage_pass": True,
            "gt45_clean_count": gt45_clean_count,
            "gt45_threshold": 40,
            "needs_stage0b_supplementation": g0_needs_stage0b,
        },
        "summary_raw_train": summarize_strata(train_rows),
        "summary_clean_train": summarize_strata(train_clean),
        "threshold_sensitivity_grid": grid,
        "train_clean": train_clean,
        "val_ok": val_rows,
    }
    p_train_clean = args.out_dir / "train_clean_v2_manifest.json"
    p_train_clean.write_text(json.dumps(train_clean_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # Non-destructive diagnostic strata tags for val_ok, test_ok, gt_45_60
    gt45_60_rows = [r for r in test_rows if r["angle_bucket_p90"] == "gt_45"] + list(gt45_ext_rows)
    eval_strata = {
        "experiment": "EXP-20261213-01",
        "generated_at": now_iso(),
        "tag_definitions": {
            "active_speech": "gt_real_sync_valid and gt_real_lse_c >= 3.0",
            "low_light": "face_brightness < 55.0",
            "dynamic_turn": "yaw_min_abs < 12.0 and yaw_max_abs > 30.0",
            "cross_zero_swing": "yaw_signed_min < -15.0 and yaw_signed_max > 15.0",
        },
        "summaries": {
            "val_ok_225": summarize_strata(val_rows),
            "test_ok_200": summarize_strata(test_rows),
            "gt_45_60": summarize_strata(gt45_60_rows),
        },
        "tags_by_clip": {
            r["clip_id"]: {
                "audit_split": r["audit_split"],
                "bucket": r["angle_bucket_p90"],
                "ytb_id": r["ytb_id"],
                "usable_t": r["usable_t"],
                "open_std": r["open_std"],
                "ds_blank_rate": r["ds_blank_rate"],
                "face_brightness": r["face_brightness"],
                "gt_real_lse_c": r["gt_real_lse_c"],
                "yaw_min_abs": r["yaw_min_abs"],
                "yaw_max_abs": r["yaw_max_abs"],
                "yaw_signed_min": r["yaw_signed_min"],
                "yaw_signed_max": r["yaw_signed_max"],
                "roll_p90_abs": r["roll_p90_abs"],
                **r["tags"],
            }
            for r in (val_rows + test_rows + gt45_ext_rows)
        },
    }
    p_eval_strata = args.out_dir / "eval_strata_tags_v2.json"
    p_eval_strata.write_text(json.dumps(eval_strata, ensure_ascii=False, indent=2), encoding="utf-8")

    # Cross-audio 40 manifest
    ca40 = build_cross_audio_40(test_rows, gt45_ext_rows, seed=args.seed)
    p_ca40 = args.out_dir / "cross_audio_40.json"
    p_ca40.write_text(json.dumps(ca40, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary JSON
    summary = {
        "experiment": "EXP-20261213-01",
        "generated_at": now_iso(),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "peak_vram_mib": peak_vram_mib,
        "leakage_check": leak_report,
        "gate_g0": train_clean_manifest["gate_g0"],
        "splits": {
            "train_raw_846": summarize_strata(train_rows),
            "train_clean_primary": summarize_strata(train_clean),
            "val_ok_225": summarize_strata(val_rows),
            "test_ok_200": summarize_strata(test_rows),
            "gt_45_60": summarize_strata(gt45_60_rows),
        },
        "threshold_sensitivity_grid": grid,
        "cross_audio_40_summary": ca40["summary"],
    }
    p_summary = args.out_dir / "stage0_summary.json"
    p_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write SHA256 hashes
    hash_targets = [
        p_summary,
        p_train_clean,
        p_eval_strata,
        p_ca40,
        cache_dir / "audit_train_ok.json",
        cache_dir / "audit_val_ok.json",
        cache_dir / "audit_test_ok.json",
        cache_dir / "audit_gt45_ext.json",
    ]
    hlines = [f"{sha256_file(p)}  {p.relative_to(args.out_dir).as_posix()}" for p in hash_targets]
    (args.out_dir / "hashes_stage0.sha256").write_text("\n".join(hlines) + "\n", encoding="utf-8")

    print("=== STAGE 0 SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
