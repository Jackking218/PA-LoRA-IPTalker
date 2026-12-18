#!/usr/bin/env python3
"""Unified internal & geometric evaluator from final MP4 videos across all 7 arms (EXP-20261127-01)."""

import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import mediapipe as mp_lib
import numpy as np
import torch

EXP26_REPRO = Path(__file__).resolve().parents[1] / "palora"
if str(EXP26_REPRO) not in sys.path:
    sys.path.insert(0, str(EXP26_REPRO))

from run_exp01_full_ablation import (  # noqa: E402
    MOUTH_LIP_INDEX,
    SyncNetPerception,
    lap_var,
    normalized_mouth_opening,
    ssim_patch,
    tenengrad,
)

TZ_SH = timezone(timedelta(hours=8))

BUCKET_ORDER = ("gt_45", "30_45", "15_30", "le_15", "hdtf_val_ref", "hdtf_holdout")


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def load_test_entries(manifest_path: Path) -> list:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = []
    for item in man["test_ok"]:
        cdir = Path(item["clip_dir"])
        meta = np.load(cdir / "meta.npz")
        ds = np.load(Path(item["ds_npy_path"]))
        usable_t = min(int(meta["lms_crop"].shape[0]), int(ds.shape[0]), int(meta["yaws"].shape[0]))
        if usable_t < 12:
            continue
        ent = dict(item)
        ent["usable_t"] = usable_t
        entries.append(ent)
    return entries


def read_mp4_frames_rgb(mp4_path: Path, max_frames: int) -> list:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")
    frames = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != max_frames:
        raise RuntimeError(f"Frame count mismatch for {mp4_path}: got {len(frames)}, expected {max_frames}")
    return frames


def crop_320x416_from_full_rgb(full_rgb: np.ndarray, crop_box: np.ndarray, pad: int) -> np.ndarray:
    x0, y0, x1, y1, _ = [int(v) for v in crop_box]
    padded = cv2.copyMakeBorder(full_rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    return cv2.resize(padded[y0:y1, x0:x1], (320, 416), interpolation=cv2.INTER_AREA)


def build_gt_facemesh_cache(entries: list, cache_path: Path) -> dict:
    if cache_path.exists():
        print(f"[{now_iso()}] Loading cached GT FaceMesh: {cache_path}", flush=True)
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return {cid: {int(t): tuple(v) for t, v in d.items()} for cid, d in raw.items()}

    t0 = time.time()
    cache = {}
    face_mesh = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    try:
        for ent in entries:
            cdir = Path(ent["clip_dir"])
            usable_t = ent["usable_t"]
            per_t = {}
            for t in range(0, usable_t, 2):
                full_gt = cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg"))
                r_gt = face_mesh.process(cv2.cvtColor(full_gt, cv2.COLOR_BGR2RGB))
                if r_gt.multi_face_landmarks:
                    per_t[t] = (True, normalized_mouth_opening(r_gt.multi_face_landmarks[0].landmark))
                else:
                    per_t[t] = (False, None)
            cache[ent["clip_id"]] = per_t
    finally:
        face_mesh.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    print(f"[{now_iso()}] Built GT FaceMesh cache for {len(entries)} clips in {time.time() - t0:.1f}s", flush=True)
    return cache


def aggregate_internal_results(rows: list) -> dict:
    def agg_sub(sub: list) -> dict:
        if not sub:
            return {"clips": 0}
        out = {"clips": len(sub)}
        keys = (
            "mean_gate_w", "mouth_open_mae", "mouth_tenengrad_ratio", "mouth_laplacian_ratio",
            "mouth_ssim", "mouth_psnr", "mouth_l1", "syncnet_score", "gen_face_det_rate", "mouth_temp_diff_ratio",
        )
        for k in keys:
            vals = [r[k] for r in sub if r.get(k) is not None and math.isfinite(r[k])]
            out[k] = round(float(np.mean(vals)), 5) if vals else None
        return out

    buckets = {b: agg_sub([r for r in rows if r["bucket"] == b]) for b in BUCKET_ORDER}
    buckets["hdtf_probe7"] = agg_sub([r for r in rows if r["bucket"] == "hdtf_val_ref" and r.get("in_probe_val")])
    buckets["hdtf_all"] = agg_sub([r for r in rows if r["bucket"] in ("hdtf_val_ref", "hdtf_holdout")])
    return {
        "overall_celebvhq": agg_sub([r for r in rows if r["source"] == "celebvhq"]),
        "by_bucket": buckets,
    }


@torch.no_grad()
def evaluate_arm_internal(
    arm_name: str,
    entries: list,
    gt_cache: dict,
    vid_dir: Path,
    syncnet_ckpt: Path,
    eval_cache_dir: Path,
    infer_stats_path: Path = None,
) -> dict:
    cache_p = eval_cache_dir / f"internal_{arm_name}.json"
    if cache_p.exists():
        print(f"[{now_iso()}] Reusing cached internal eval for {arm_name}: {cache_p}", flush=True)
        return json.loads(cache_p.read_text(encoding="utf-8"))

    t0 = time.time()
    gate_map = {}
    if infer_stats_path is not None and infer_stats_path.exists():
        ist = json.loads(infer_stats_path.read_text(encoding="utf-8"))
        for cid, info in ist.get("per_clip", {}).items():
            if "mean_gate_w" in info:
                gate_map[cid] = float(info["mean_gate_w"])

    net_lipsync = SyncNetPerception(str(syncnet_ckpt)).cuda().eval()
    face_mesh = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )

    clip_results = []
    try:
        for c_idx, ent in enumerate(entries):
            cid = ent["clip_id"]
            cdir = Path(ent["clip_dir"])
            usable_t = ent["usable_t"]
            meta = np.load(cdir / "meta.npz")
            ds = np.load(Path(ent["ds_npy_path"]))
            lms_crop = meta["lms_crop"]
            crop_boxes = meta["crop_boxes"]
            pad = int(meta["pad"])

            gen_full_rgb = read_mp4_frames_rgb(vid_dir / f"{cid}.mp4", usable_t)
            gt_crops_u8 = [
                cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB)
                for t in range(usable_t)
            ]
            gen_crops_u8 = [
                crop_320x416_from_full_rgb(gen_full_rgb[t], crop_boxes[t], pad)
                for t in range(usable_t)
            ]

            l1s, psnrs, ssims, ten_ratios, lap_ratios = [], [], [], [], []
            diff_gen_temp, diff_gt_temp = [], []
            for t in range(usable_t):
                mpts = lms_crop[t, MOUTH_LIP_INDEX]
                rx0 = max(0, int(math.floor(np.min(mpts[:, 0]))) - 20)
                rx1 = min(320, int(math.ceil(np.max(mpts[:, 0]))) + 20)
                ry0 = max(0, int(math.floor(np.min(mpts[:, 1]))) - 20)
                ry1 = min(416, int(math.ceil(np.max(mpts[:, 1]))) + 20)
                if rx1 - rx0 < 16 or ry1 - ry0 < 16:
                    continue
                gt_roi = gt_crops_u8[t][ry0:ry1, rx0:rx1]
                gn_roi = gen_crops_u8[t][ry0:ry1, rx0:rx1]
                diff = np.abs(gt_roi.astype(np.float64) - gn_roi.astype(np.float64))
                l1 = float(np.mean(diff))
                mse = float(np.mean(diff * diff))
                psnr = 20.0 * math.log10(255.0 / math.sqrt(max(mse, 1e-8)))
                l1s.append(l1)
                psnrs.append(psnr)
                ssims.append(ssim_patch(gt_roi, gn_roi))
                gt_g = cv2.cvtColor(gt_roi, cv2.COLOR_RGB2GRAY)
                gn_g = cv2.cvtColor(gn_roi, cv2.COLOR_RGB2GRAY)
                tg_gt = tenengrad(gt_g)
                lv_gt = lap_var(gt_g)
                if tg_gt > 1e-6:
                    ten_ratios.append(tenengrad(gn_g) / tg_gt)
                if lv_gt > 1e-6:
                    lap_ratios.append(lap_var(gn_g) / lv_gt)
                if t > 0:
                    gt_prev = gt_crops_u8[t - 1][ry0:ry1, rx0:rx1].astype(np.float64)
                    gn_prev = gen_crops_u8[t - 1][ry0:ry1, rx0:rx1].astype(np.float64)
                    diff_gt_temp.append(float(np.mean(np.abs(gt_roi.astype(np.float64) - gt_prev))))
                    diff_gen_temp.append(float(np.mean(np.abs(gn_roi.astype(np.float64) - gn_prev))))

            sync_scores = []
            gen_stack_01 = np.stack(gen_crops_u8, axis=0).astype(np.float32) / 255.0
            for ws in range(0, usable_t - 8, 2):
                patch5 = gen_stack_01[ws + 2:ws + 7, 128:384, 32:288, :]
                patch_cat = torch.from_numpy(patch5).permute(0, 3, 1, 2).reshape(1, 15, 256, 256).cuda()
                ds_win = torch.from_numpy(ds[ws:ws + 9]).permute(1, 0).unsqueeze(0).float().cuda()
                sc = net_lipsync(patch_cat, ds_win)
                sync_scores.append(float(sc.mean().item()))

            open_errs = []
            det_gen = 0
            eval_frames_n = 0
            gt_clip_cache = gt_cache[cid]
            for t in range(0, usable_t, 2):
                eval_frames_n += 1
                r_gn = face_mesh.process(gen_full_rgb[t])
                ok_gn = bool(r_gn.multi_face_landmarks)
                if ok_gn:
                    det_gen += 1
                ok_gt, o_gt = gt_clip_cache[t]
                if ok_gt and ok_gn and o_gt is not None:
                    o_gn = normalized_mouth_opening(r_gn.multi_face_landmarks[0].landmark)
                    open_errs.append(abs(o_gn - o_gt))

            temp_ratio = float(np.mean(diff_gen_temp) / max(float(np.mean(diff_gt_temp)), 1e-6)) if diff_gen_temp else float("nan")
            clip_results.append({
                "clip_id": cid,
                "source": ent["source"],
                "bucket": ent["angle_bucket_p90"],
                "in_probe_val": bool(ent.get("in_probe_val", False)),
                "usable_t": usable_t,
                "mean_gate_w": gate_map.get(cid, 0.0),
                "mouth_open_mae": float(np.mean(open_errs)) if open_errs else float("nan"),
                "mouth_tenengrad_ratio": float(np.median(ten_ratios)) if ten_ratios else float("nan"),
                "mouth_laplacian_ratio": float(np.median(lap_ratios)) if lap_ratios else float("nan"),
                "mouth_ssim": float(np.mean(ssims)) if ssims else float("nan"),
                "mouth_psnr": float(np.mean(psnrs)) if psnrs else float("nan"),
                "mouth_l1": float(np.mean(l1s)) if l1s else float("nan"),
                "syncnet_score": float(np.mean(sync_scores)) if sync_scores else float("nan"),
                "gen_face_det_rate": det_gen / max(1, eval_frames_n),
                "mouth_temp_diff_ratio": temp_ratio,
                "joint_open_frames": len(open_errs),
            })
            if (c_idx + 1) % 50 == 0 or (c_idx + 1) == len(entries):
                print(f"[{now_iso()}]   [internal:{arm_name}] {c_idx + 1}/{len(entries)}", flush=True)
    finally:
        face_mesh.close()
        del net_lipsync
        gc.collect()
        torch.cuda.empty_cache()

    agg = aggregate_internal_results(clip_results)
    res = {
        "arm": arm_name,
        "elapsed_seconds": round(time.time() - t0, 3),
        "overall_celebvhq": agg["overall_celebvhq"],
        "by_bucket": agg["by_bucket"],
        "per_clip": clip_results,
    }
    eval_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{now_iso()}] Finished internal [{arm_name}] in {res['elapsed_seconds']}s: overall={res['overall_celebvhq']}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", type=Path, default=Path("data/test_manifest_v1.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("runs/EXP-20261127-01"))
    parser.add_argument("--syncnet-ckpt", type=Path, default=Path("weights/syncnet_256mouth.pth"))
    parser.add_argument("--arms", nargs="+", default=[
        "wav2lip_256",
        "musetalk_v15",
        "arm0_frozen_orig",
        "pa_lora_full_step0600",
        "pa_lora_full_step1200",
        "ablation_no_frontend_step1200",
        "ablation_no_gate_step1200",
    ])
    parser.add_argument("--clip-ids", type=str, default=None, help="Comma-separated clip_ids")
    args = parser.parse_args()

    entries = load_test_entries(args.manifest_path)
    if args.clip_ids:
        wanted = {x.strip() for x in args.clip_ids.split(",") if x.strip()}
        entries = [e for e in entries if e["clip_id"] in wanted]

    eval_cache_dir = args.exp_dir / "results" / "eval_cache"
    gt_cache_p = args.exp_dir / "results" / ("gt_facemesh_smoke.json" if args.clip_ids else "gt_facemesh_cache.json")
    gt_cache = build_gt_facemesh_cache(entries, gt_cache_p)

    for arm in args.arms:
        vid_dir = args.exp_dir / "videos" / arm
        ist_p = args.exp_dir / "results" / f"infer_stats_{arm}.json"
        if args.clip_ids:
            # Smoke mode uses a separate temporary cache prefix
            smoke_cache = eval_cache_dir / "smoke"
            evaluate_arm_internal(arm, entries, gt_cache, vid_dir, args.syncnet_ckpt, smoke_cache, ist_p)
        else:
            evaluate_arm_internal(arm, entries, gt_cache, vid_dir, args.syncnet_ckpt, eval_cache_dir, ist_p)


if __name__ == "__main__":
    main()
