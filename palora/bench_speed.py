#!/usr/bin/env python3
"""Standardized throughput, latency, and peak VRAM benchmark for PA-LoRA v2 vs v1 vs IPTalker Orig.
Measures BS=1 and BS=8 GPU backbone speed (separating frontal g=0 bypass vs large-pose g>0 active)
and real-clip CPU frontend breakdown (PnP+smooth, CPAM v2, dyn-ref+PARA, local paste-back)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

EXP_S2_REPRO = Path(__file__).resolve().parents[1] / "palora"
if str(EXP_S2_REPRO) not in sys.path:
    sys.path.insert(0, str(EXP_S2_REPRO))

from eval_v2_ckpt import load_v2_model  # noqa: E402
from frontend_v2 import (  # noqa: E402
    compute_cpam_mask_v2,
    compute_smoothed_rigid_poses,
    extract_cheek_lab_stats,
    extract_ref_mouth_para_v2,
    flip_crop_and_lms,
    paste_back_crop_local_v2,
    select_dynamic_refs_sequence,
)


@torch.no_grad()
def bench_gpu_arm(label: str, net_g: Path, ckpt: Path | None, bs: int, yaw_val: float, luma_val: float, n_iters: int = 24) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, cfg = load_v2_model(net_g, ckpt)
    msk = torch.rand(bs, 3, 416, 320, device="cuda")
    mbin = torch.ones(bs, 1, 416, 320, device="cuda")
    ref = torch.rand(bs, 15, 416, 320, device="cuda")
    rm = torch.rand(bs, 5, 3, 256, 256, device="cuda")
    ds = torch.rand(bs, 29, 5, device="cuda")
    ay = torch.full((bs,), float(yaw_val), device="cuda")
    luma = torch.full((bs,), float(luma_val), device="cuda")

    def run_once():
        if cfg.get("is_orig"):
            return model(msk, ref, rm, ds)
        if cfg.get("is_v1_legacy"):
            return model(msk, ref, rm, ds, ay)
        return model(msk, ref, rm, ds, ay, mask_bin=mbin, face_luma=luma)

    # Warmup
    for _ in range(5):
        _ = run_once()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = run_once()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    total_frames = bs * n_iters
    fps = total_frames / dt
    ms_per_frame = 1000.0 * dt / total_frames
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
    peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)

    del model, msk, mbin, ref, rm, ds, ay, luma
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "label": label,
        "bs": bs,
        "yaw": yaw_val,
        "luma": luma_val,
        "frames_timed": total_frames,
        "fps": round(fps, 2),
        "ms_per_frame": round(ms_per_frame, 2),
        "peak_vram_allocated_mib": round(peak_alloc, 1),
        "peak_vram_reserved_mib": round(peak_res, 1),
    }


def bench_cpu_frontend(manifest_path: Path, n_clips: int = 12) -> dict:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Balanced sample: 4 gt_45, 4 30_45, 4 hdtf/le_15
    picks = []
    for b in ("gt_45", "30_45", "le_15"):
        sub = [e for e in man["val_ok"] if e["angle_bucket_p90"] == b][: (n_clips // 3)]
        picks.extend(sub)

    t_pnp = t_cpam = t_dyn_para = t_paste = 0.0
    total_frames = 0
    for ent in picks:
        cdir = Path(ent["clip_dir"])
        with np.load(cdir / "meta.npz") as meta:
            raw_yaws = meta["yaws"].copy()
            raw_rolls = meta["rolls"].copy()
            lms_crop = meta["lms_crop"].copy()
            lms_orig = meta["lms_orig"].copy()
            crop_boxes = meta["crop_boxes"].copy()
            pad = int(meta["pad"])
            orig_wh = tuple(int(v) for v in meta["orig_wh"])
        T = min(len(raw_yaws), 80)
        crops_rgb01 = [
            cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            for t in range(T)
        ]
        full_gts = [cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg")) for t in range(T)]
        dummy_gen = [np.clip(np.rint(crops_rgb01[t] * 255.0), 0, 255).astype(np.uint8) for t in range(T)]

        t0 = time.perf_counter()
        yaws_sm, _ = compute_smoothed_rigid_poses(lms_orig[:T], orig_wh, raw_yaws[:T], raw_rolls[:T], smooth_win=5)
        t_pnp += time.perf_counter() - t0

        t0 = time.perf_counter()
        for t in range(T):
            _ = compute_cpam_mask_v2(lms_crop[t], abs(float(yaws_sm[t])), 12.0, 40.0)
        t_cpam += time.perf_counter() - t0

        t0 = time.perf_counter()
        lab = extract_cheek_lab_stats(crops_rgb01, lms_crop[:T])
        seq = select_dynamic_refs_sequence(yaws_sm, lab)
        mir_cache = {}
        for t in range(T):
            ay = abs(float(yaws_sm[t]))
            for r_idx, mir in seq[t]:
                if mir:
                    if r_idx not in mir_cache:
                        mir_cache[r_idx] = flip_crop_and_lms(crops_rgb01[r_idx], lms_crop[r_idx])
                    im_r, lm_r = mir_cache[r_idx]
                else:
                    im_r, lm_r = crops_rgb01[r_idx], lms_crop[r_idx]
                _ = extract_ref_mouth_para_v2(im_r, lm_r, abs(float(yaws_sm[r_idx])), ay, 12.0, 40.0)
        t_dyn_para += time.perf_counter() - t0

        t0 = time.perf_counter()
        for t in range(T):
            _ = paste_back_crop_local_v2(full_gts[t], dummy_gen[t], lms_orig[t], crop_boxes[t], pad, abs(float(yaws_sm[t])), 12.0, 40.0)
        t_paste += time.perf_counter() - t0
        total_frames += T

    total_cpu = t_pnp + t_cpam + t_dyn_para + t_paste
    return {
        "clips_benchmarked": len(picks),
        "frames_benchmarked": total_frames,
        "pnp_smooth_ms_per_frame": round(1000.0 * t_pnp / total_frames, 3),
        "cpam_v2_ms_per_frame": round(1000.0 * t_cpam / total_frames, 3),
        "dyn_ref_para_ms_per_frame": round(1000.0 * t_dyn_para / total_frames, 3),
        "local_paste_ms_per_frame": round(1000.0 * t_paste / total_frames, 3),
        "total_cpu_frontend_ms_per_frame": round(1000.0 * total_cpu / total_frames, 3),
        "cpu_frontend_fps": round(total_frames / total_cpu, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v2-ckpt", type=Path, required=True)
    parser.add_argument("--v1-ckpt", type=Path, default=Path("checkpoints/pa_lora_iptalker_s456_ema.pth"))
    parser.add_argument("--net-g", type=Path, default=Path("weights/IPTalker_checkpoint.net_g.pth"))
    parser.add_argument("--manifest", type=Path, default=Path("manifests/train_clean_v2_final_manifest.json"))
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    gpu_rows = []
    for bs in (1, 8):
        n_it = 64 if bs == 1 else 20
        gpu_rows.append(bench_gpu_arm("IPTalker_Orig", args.net_g, None, bs, 45.0, 120.0, n_iters=n_it))
        gpu_rows.append(bench_gpu_arm("PA-LoRA_v1_active", args.net_g, args.v1_ckpt, bs, 45.0, 120.0, n_iters=n_it))
        gpu_rows.append(bench_gpu_arm("PA-LoRA_v2_frontal_bypass", args.net_g, args.v2_ckpt, bs, 5.0, 120.0, n_iters=n_it))
        gpu_rows.append(bench_gpu_arm("PA-LoRA_v2_active_large_pose", args.net_g, args.v2_ckpt, bs, 45.0, 60.0, n_iters=n_it))

    cpu_stats = bench_cpu_frontend(args.manifest, n_clips=12)
    payload = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_benchmarks": gpu_rows,
        "cpu_frontend_benchmark": cpu_stats,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== GPU BENCHMARKS ===")
    for r in gpu_rows:
        print(f"BS={r['bs']} {r['label']:30s} | {r['fps']:6.2f} fps | {r['ms_per_frame']:6.2f} ms/f | VRAM={r['peak_vram_allocated_mib']:6.1f}/{r['peak_vram_reserved_mib']:6.1f} MiB")
    print("=== CPU FRONTEND ===")
    print(json.dumps(cpu_stats, indent=2))


if __name__ == "__main__":
    main()
