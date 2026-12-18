#!/usr/bin/env python3
"""EXP-20261213-02 Stage 1: Zero-Retrain Pillar A Frontend & Inference Ablation
(Reuses frozen v1 pa_lora_full_step1200.pth; strictly separates A1, A2, A3)."""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

EXP26_REPRO = Path(__file__).resolve().parents[2] / "palora"
THIS_DIR = Path(__file__).resolve().parent
for _p in (EXP26_REPRO, THIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_exp01_full_ablation import (  # noqa: E402
    IPTalker,
    MOUTH_LIP_INDEX,
    build_pa_lora_model,
    compute_compact_asym_mask,
    compute_mask_by_mode,
    extract_ref_mouth_by_mode,
    load_net_g_sd,
    paste_back_crop,
    pick_five_refs,
    smoothstep_np,
)
from frontend_v2 import (  # noqa: E402
    compute_compact_asym_mask_v2,
    compute_cpam_mask_v2,
    compute_smoothed_rigid_poses,
    extract_cheek_lab_stats,
    extract_ref_mouth_para_v2,
    flip_crop_and_lms,
    paste_back_crop_local_v2,
    select_dynamic_refs_sequence,
)

TZ_SH = timezone(timedelta(hours=8))

# 12 representative diagnostic clips (Q01/Q11/Q12/Q20/Q06/Q13/Q15/Q08 + 4 HDTF)
PROBE12_CLIP_IDS = [
    "1j4ITRCTJL4_2",          # Q01: gt_45, cross-zero + dark
    "2hs-yt-Pmk0_0",          # Q11: gt_45, lip clipping + wide opening
    "2-5AqwcNgCw_2",          # Q12: 30_45, dark + dynamic turn + glasses/upper-face
    "0tjBBO2SUbE_2",          # Q20: 30_45, dynamic turn + red lipstick + upper-face
    "0YGtaYHJQaU_3",          # Q06: gt_45
    "-u066G59i-s_1",          # Q13: 30_45
    "1zzQuzIeWHw_2",          # Q15: gt_45, beard + profile
    "2F4ExP0q6RU_1",          # Q08: gt_45, low light
    "hdtf_BobGoodlatte0",     # Q03: HDTF holdout
    "hdtf_BobCorker",         # Q07: HDTF holdout
    "hdtf_CathyMcMorrisRodgers2",  # Q09: HDTF val_ref
    "hdtf_DebFischer1",       # Q18: HDTF val_ref
]


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def enable_true_zero_gate_bypass(model: torch.nn.Module) -> int:
    """Monkey-patch _PoseGatedLoRABase wrappers to skip lora_A/lora_B entirely when all g == 0."""
    patched = 0
    for m in model.modules():
        if hasattr(m, "base") and hasattr(m, "lora_A") and hasattr(m, "lora_B") and hasattr(m, "gate_ctx"):
            def _make_fast_fwd(mod):
                def _fast_fwd(x: torch.Tensor) -> torch.Tensor:
                    base_out = mod.base(x)
                    g = mod.gate_ctx.g
                    if g is not None and bool(torch.all(g <= 1e-6)):
                        return base_out
                    delta = mod.lora_B(mod.lora_A(x))
                    return base_out + mod._apply_gate(x.shape[0], delta)
                return _fast_fwd
            m.forward = _make_fast_fwd(m)
            patched += 1
    return patched


def load_entries(manifest_path: Path, split_key: str = "test_ok") -> list[dict]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = []
    for item in man[split_key]:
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


def check_valid_mp4(mp4_path: Path, expected_frames: int) -> bool:
    if not mp4_path.exists() or mp4_path.stat().st_size < 1024:
        return False
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return False
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return abs(n - expected_frames) <= 1


def audit_cpam_lip_leakage(entries: list[dict]) -> dict:
    """Quantify lip-landmark leakage rate of v1 CPAM vs v2 lip-safe CPAM across all frames."""
    v1_leaked_frames = 0
    v2_leaked_frames = 0
    v1_max_frac = 0.0
    v2_max_frac = 0.0
    total_frames = 0
    gt45_frames = 0
    v1_gt45_leaked = 0
    v2_gt45_leaked = 0

    for ent in entries:
        cdir = Path(ent["clip_dir"])
        usable_t = ent["usable_t"]
        with np.load(cdir / "meta.npz") as meta:
            lms_crop = meta["lms_crop"][:usable_t]
            yaws = meta["yaws"][:usable_t]
        for t in range(0, usable_t, 2):
            ay = abs(float(yaws[t]))
            if ay <= 12.0:
                continue
            pts = np.rint(lms_crop[t, MOUTH_LIP_INDEX, :]).astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, 319)
            pts[:, 1] = np.clip(pts[:, 1], 0, 415)
            m1 = compute_compact_asym_mask(lms_crop[t])
            m2 = compute_compact_asym_mask_v2(lms_crop[t])
            f1 = float(np.mean(m1[pts[:, 1], pts[:, 0]] == 0))
            f2 = float(np.mean(m2[pts[:, 1], pts[:, 0]] == 0))
            total_frames += 1
            if f1 > 0.0:
                v1_leaked_frames += 1
                v1_max_frac = max(v1_max_frac, f1)
            if f2 > 0.0:
                v2_leaked_frames += 1
                v2_max_frac = max(v2_max_frac, f2)
            if ay > 45.0:
                gt45_frames += 1
                if f1 > 0.0:
                    v1_gt45_leaked += 1
                if f2 > 0.0:
                    v2_gt45_leaked += 1

    return {
        "sampled_nonfrontal_frames": total_frames,
        "v1_leaked_frame_ratio": round(v1_leaked_frames / max(1, total_frames), 5),
        "v1_max_lip_pts_leaked_frac": round(v1_max_frac, 5),
        "v2_leaked_frame_ratio": round(v2_leaked_frames / max(1, total_frames), 5),
        "v2_max_lip_pts_leaked_frac": round(v2_max_frac, 5),
        "sampled_gt45_frames": gt45_frames,
        "v1_gt45_leaked_frame_ratio": round(v1_gt45_leaked / max(1, gt45_frames), 5),
        "v2_gt45_leaked_frame_ratio": round(v2_gt45_leaked / max(1, gt45_frames), 5),
    }


@torch.no_grad()
def audit_real_frontal_leakage(entries: list[dict], net_g_frozen: Path, lora_ckpt: Path, seed: int = 456) -> dict:
    """Verify D7 fix on real clips: compare generator crop output on |yaw_t| <= 12 deg frames
    against frozen IPTalker Orig (same 5 refs), contrasting v1 PARA vs v2 target-coupled PARA."""
    bb = IPTalker(3, 15, 29).cuda()
    bb.load_state_dict(load_net_g_sd(net_g_frozen), strict=True)
    bb.eval()

    ckpt = torch.load(lora_ckpt, map_location="cpu")
    pa = build_pa_lora_model(net_g_frozen, rank=int(ckpt["rank"]), alpha=float(ckpt["alpha"]), gate_mode="smoothstep")
    pa.load_lora_state_dict(ckpt["lora"])
    pa.eval()
    enable_true_zero_gate_bypass(pa)

    v1_max_diff_u8 = 0.0
    v2_max_diff_u8 = 0.0
    v1_leaked_clips = 0
    v2_leaked_clips = 0
    checked_clips = 0
    checked_frames = 0

    for c_idx, ent in enumerate(entries):
        cdir = Path(ent["clip_dir"])
        usable_t = ent["usable_t"]
        with np.load(cdir / "meta.npz") as meta:
            yaws = meta["yaws"][:usable_t].copy()
            lms_crop = meta["lms_crop"][:usable_t].copy()
        frontal_ts = [t for t in range(usable_t) if abs(float(yaws[t])) <= 12.0]
        if not frontal_ts:
            continue
        checked_clips += 1
        sample_ts = frontal_ts[:6]
        checked_frames += len(sample_ts)

        ds = np.load(Path(ent["ds_npy_path"]))
        ds_pad = np.pad(ds[:usable_t], ((2, 2), (0, 0)), mode="edge")
        rng = random.Random(seed + c_idx)
        ref_indices = pick_five_refs(usable_t, (-1, -1), rng)

        ref_imgs, rm_orig, rm_v1, rm_v2 = [], [], [], []
        for r_idx in ref_indices:
            rgb01 = cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{r_idx:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ref_imgs.append(rgb01)
            rm_orig.append(extract_ref_mouth_by_mode(rgb01, lms_crop[r_idx], abs(float(yaws[r_idx])), "original"))
            rm_v1.append(extract_ref_mouth_by_mode(rgb01, lms_crop[r_idx], abs(float(yaws[r_idx])), "pa"))
            rm_v2.append(extract_ref_mouth_para_v2(rgb01, lms_crop[r_idx], abs(float(yaws[r_idx])), abs_yaw_target=5.0))

        bs = len(sample_ts)
        ref_t = torch.from_numpy(np.concatenate(ref_imgs, axis=2)).permute(2, 0, 1).unsqueeze(0).expand(bs, -1, -1, -1).float().cuda()
        rm_orig_t = torch.from_numpy(np.stack(rm_orig, 0)).permute(0, 3, 1, 2).unsqueeze(0).expand(bs, -1, -1, -1, -1).float().cuda()
        rm_v1_t = torch.from_numpy(np.stack(rm_v1, 0)).permute(0, 3, 1, 2).unsqueeze(0).expand(bs, -1, -1, -1, -1).float().cuda()
        rm_v2_t = torch.from_numpy(np.stack(rm_v2, 0)).permute(0, 3, 1, 2).unsqueeze(0).expand(bs, -1, -1, -1, -1).float().cuda()

        msks, dss, ays = [], [], []
        for t in sample_ts:
            rgb01 = cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ay = abs(float(yaws[t]))
            m = compute_mask_by_mode(lms_crop[t], ay, "original")
            mk = rgb01.copy()
            mk[m > 0] = 0.0
            msks.append(mk)
            dss.append(ds_pad[t:t + 5])
            ays.append(ay)
        msk_t = torch.from_numpy(np.stack(msks, 0)).permute(0, 3, 1, 2).float().cuda()
        ds_t = torch.from_numpy(np.stack(dss, 0)).permute(0, 2, 1).float().cuda()
        ay_t = torch.tensor(ays, dtype=torch.float32, device=msk_t.device)

        out_orig = bb(msk_t, ref_t, rm_orig_t, ds_t)
        out_v1 = pa(msk_t, ref_t, rm_v1_t, ds_t, ay_t)
        out_v2 = pa(msk_t, ref_t, rm_v2_t, ds_t, ay_t)

        d1 = float(torch.max(torch.abs(out_v1 - out_orig)).item()) * 255.0
        d2 = float(torch.max(torch.abs(out_v2 - out_orig)).item()) * 255.0
        v1_max_diff_u8 = max(v1_max_diff_u8, d1)
        v2_max_diff_u8 = max(v2_max_diff_u8, d2)
        if d1 > 0.5:
            v1_leaked_clips += 1
        if d2 > 1e-3:
            v2_leaked_clips += 1

    del bb, pa
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "checked_clips_with_frontal_frames": checked_clips,
        "checked_frontal_frames": checked_frames,
        "v1_leaked_clips_gt_0p5px": v1_leaked_clips,
        "v1_max_diff_255": round(v1_max_diff_u8, 4),
        "v2_leaked_clips_gt_1e3px": v2_leaked_clips,
        "v2_max_diff_255": round(v2_max_diff_u8, 6),
    }


@torch.no_grad()
def infer_stage1_arm(
    arm_name: str,
    entries: list[dict],
    net_g_frozen: Path,
    lora_ckpt: Path,
    out_dir: Path,
    stats_path: Path,
    use_a1_cpam_smooth_para: bool,
    use_a2_dyn_ref: bool,
    use_a3_local_paste: bool,
    eval_bs: int = 8,
    seed: int = 456,
) -> dict:
    t0 = time.time()
    arm_vid_dir = out_dir / arm_name
    arm_vid_dir.mkdir(parents=True, exist_ok=True)

    if stats_path.exists():
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        if cached.get("completed_clips") == len(entries) and all(
            check_valid_mp4(arm_vid_dir / f"{e['clip_id']}.mp4", e["usable_t"]) for e in entries
        ):
            print(f"[{now_iso()}] [{arm_name}] Already complete ({len(entries)} clips), skipping.", flush=True)
            return cached

    ckpt = torch.load(lora_ckpt, map_location="cpu")
    model = build_pa_lora_model(net_g_frozen, rank=int(ckpt["rank"]), alpha=float(ckpt["alpha"]), gate_mode="smoothstep")
    model.load_lora_state_dict(ckpt["lora"])
    model.eval()
    patched_n = enable_true_zero_gate_bypass(model)
    print(f"[{now_iso()}] [{arm_name}] Loaded v1 ckpt with {patched_n} true g==0 bypass layers", flush=True)

    torch.cuda.reset_peak_memory_stats()
    per_clip_stats = {}
    generated_new = 0
    reused = 0
    total_cpu_fe_s = 0.0
    total_gpu_s = 0.0
    total_paste_s = 0.0
    total_frames = 0
    bypassed_frames = 0

    try:
        for c_idx, ent in enumerate(entries):
            cid = ent["clip_id"]
            cdir = Path(ent["clip_dir"])
            out_mp4 = arm_vid_dir / f"{cid}.mp4"
            usable_t = ent["usable_t"]
            total_frames += usable_t

            with np.load(cdir / "meta.npz") as meta:
                raw_yaws = meta["yaws"][:usable_t].copy()
                raw_rolls = meta["rolls"][:usable_t].copy()
                lms_crop = meta["lms_crop"][:usable_t].copy()
                lms_orig = meta["lms_orig"][:usable_t].copy()
                crop_boxes = meta["crop_boxes"][:usable_t].copy()
                pad = int(meta["pad"])
                orig_wh = tuple(int(v) for v in meta["orig_wh"])

            if use_a1_cpam_smooth_para:
                yaws_use, _ = compute_smoothed_rigid_poses(lms_orig, orig_wh, raw_yaws, raw_rolls, smooth_win=5)
            else:
                yaws_use = raw_yaws

            mean_g = float(np.mean([smoothstep_np(abs(float(y))) for y in yaws_use]))
            if check_valid_mp4(out_mp4, usable_t):
                reused += 1
                per_clip_stats[cid] = {"usable_t": usable_t, "mean_gate_w": round(mean_g, 6), "reused": True}
                continue

            t_fe0 = time.time()
            ds = np.load(Path(ent["ds_npy_path"]))
            ds_pad = np.pad(ds[:usable_t], ((2, 2), (0, 0)), mode="edge")
            crops_rgb01 = [
                cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                for t in range(usable_t)
            ]

            if use_a2_dyn_ref:
                lab_stats = extract_cheek_lab_stats(crops_rgb01, lms_crop)
                dyn_refs_seq = select_dynamic_refs_sequence(yaws_use, lab_stats)
                mirrored_cache = {}
            else:
                rng = random.Random(seed + c_idx)
                fixed_refs = [(ri, False) for ri in pick_five_refs(usable_t, (-1, -1), rng)]
                dyn_refs_seq = [fixed_refs] * usable_t
                mirrored_cache = {}

            def get_ref_img_lms_yaw(r_idx: int, mir: bool):
                if not mir:
                    return crops_rgb01[r_idx], lms_crop[r_idx], abs(float(yaws_use[r_idx]))
                if r_idx not in mirrored_cache:
                    mirrored_cache[r_idx] = flip_crop_and_lms(crops_rgb01[r_idx], lms_crop[r_idx])
                img_f, lms_f = mirrored_cache[r_idx]
                return img_f, lms_f, abs(float(yaws_use[r_idx]))

            # Prepare per-frame masks & reference tensors; separate g==0 frames for true zero-LoRA bypass!
            frame_inputs = []
            for t in range(usable_t):
                ay = abs(float(yaws_use[t]))
                g_val = smoothstep_np(ay)
                m_bin = compute_cpam_mask_v2(lms_crop[t], ay) if use_a1_cpam_smooth_para else compute_mask_by_mode(lms_crop[t], ay, "pa")
                masked = crops_rgb01[t].copy()
                masked[m_bin > 0] = 0.0

                r_imgs, r_ms = [], []
                for r_idx, mir in dyn_refs_seq[t]:
                    r_img, r_lms, r_ay = get_ref_img_lms_yaw(r_idx, mir)
                    if use_a1_cpam_smooth_para:
                        rm = extract_ref_mouth_para_v2(r_img, r_lms, r_ay, ay)
                    else:
                        rm = extract_ref_mouth_by_mode(r_img, r_lms, r_ay, "pa")
                    r_imgs.append(r_img)
                    r_ms.append(rm)
                ref_cat = np.concatenate(r_imgs, axis=2)
                rm_stk = np.stack(r_ms, axis=0)
                frame_inputs.append((masked, ref_cat, rm_stk, ds_pad[t:t + 5], ay, g_val <= 1e-6))

            total_cpu_fe_s += time.time() - t_fe0

            # Group frontal (g==0) vs non-frontal (g>0) indices so frontal batches truly skip all 168 LoRA layers
            t_gpu0 = time.time()
            gen_crops_u8 = [None] * usable_t
            zero_ts = [t for t in range(usable_t) if frame_inputs[t][5]]
            pos_ts = [t for t in range(usable_t) if not frame_inputs[t][5]]
            bypassed_frames += len(zero_ts)

            for group_ts in (zero_ts, pos_ts):
                for s in range(0, len(group_ts), eval_bs):
                    sub_ts = group_ts[s:s + eval_bs]
                    msk_t = torch.from_numpy(np.stack([frame_inputs[t][0] for t in sub_ts], 0)).permute(0, 3, 1, 2).float().cuda()
                    ref_t = torch.from_numpy(np.stack([frame_inputs[t][1] for t in sub_ts], 0)).permute(0, 3, 1, 2).float().cuda()
                    rm_t = torch.from_numpy(np.stack([frame_inputs[t][2] for t in sub_ts], 0)).permute(0, 1, 4, 2, 3).float().cuda()
                    ds_t = torch.from_numpy(np.stack([frame_inputs[t][3] for t in sub_ts], 0)).permute(0, 2, 1).float().cuda()
                    ay_t = torch.tensor([frame_inputs[t][4] for t in sub_ts], dtype=torch.float32, device=msk_t.device)
                    out = model(msk_t, ref_t, rm_t, ds_t, ay_t)
                    out_u8 = np.clip(np.rint(out.permute(0, 2, 3, 1).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
                    for idx_local, t_orig in enumerate(sub_ts):
                        gen_crops_u8[t_orig] = out_u8[idx_local]
            torch.cuda.synchronize()
            total_gpu_s += time.time() - t_gpu0

            t_pb0 = time.time()
            out_mp4.parent.mkdir(parents=True, exist_ok=True)
            tmp_raw = out_mp4.with_suffix(".raw.mp4")
            first_gt = cv2.imread(str(cdir / "frames_full" / "000000.jpg"))
            fh, fw = first_gt.shape[:2]
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{fw}x{fh}", "-r", "25", "-i", "pipe:0",
                "-i", str(ent["wav_path"]),
                "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-frames:v", str(usable_t),
                str(tmp_raw),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                for t in range(usable_t):
                    full_gt = first_gt if t == 0 else cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg"))
                    ay = abs(float(yaws_use[t]))
                    if use_a3_local_paste:
                        full_gen = paste_back_crop_local_v2(full_gt, gen_crops_u8[t], lms_orig[t], crop_boxes[t], pad, ay)
                    else:
                        full_gen = paste_back_crop(full_gt, gen_crops_u8[t], lms_orig[t], crop_boxes[t], pad, ay, "pa")
                    proc.stdin.write(np.ascontiguousarray(full_gen).tobytes())
                proc.stdin.close()
                err = proc.stderr.read()
                proc.wait(timeout=120)
            except Exception:
                proc.kill()
                proc.wait()
                raise
            if proc.returncode != 0:
                if tmp_raw.exists():
                    tmp_raw.unlink()
                raise RuntimeError(f"ffmpeg failed for {out_mp4}: {err.decode('utf-8', errors='ignore')}")
            tmp_raw.replace(out_mp4)
            total_paste_s += time.time() - t_pb0

            del crops_rgb01, gen_crops_u8, frame_inputs, mirrored_cache, first_gt, ds, ds_pad
            if (c_idx + 1) % 20 == 0:
                gc.collect()
            generated_new += 1
            per_clip_stats[cid] = {
                "usable_t": usable_t,
                "mean_gate_w": round(mean_g, 6),
                "bypassed_frontal_frames": len(zero_ts),
                "reused": False,
            }
            if (c_idx + 1) % 20 == 0 or (c_idx + 1) == len(entries):
                print(f"[{now_iso()}]   [{arm_name}] {c_idx + 1}/{len(entries)} done (new={generated_new})", flush=True)
    finally:
        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = round(time.time() - t0, 3)
    summary = {
        "arm": arm_name,
        "use_a1_cpam_smooth_para": use_a1_cpam_smooth_para,
        "use_a2_dyn_ref": use_a2_dyn_ref,
        "use_a3_local_paste": use_a3_local_paste,
        "ckpt_path": str(lora_ckpt),
        "completed_clips": len(entries),
        "generated_new": generated_new,
        "reused": reused,
        "total_frames": total_frames,
        "bypassed_frontal_frames": bypassed_frames,
        "elapsed_seconds": elapsed,
        "cpu_frontend_seconds": round(total_cpu_fe_s, 3),
        "gpu_backbone_seconds": round(total_gpu_s, 3),
        "paste_encode_seconds": round(total_paste_s, 3),
        "gpu_fps": round(total_frames / max(1e-6, total_gpu_s), 2) if total_gpu_s > 0 else None,
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "per_clip": per_clip_stats,
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{now_iso()}] Finished [{arm_name}] in {elapsed}s (GPU={total_gpu_s:.1f}s, {summary['gpu_fps']} FPS, bypass={bypassed_frames}/{total_frames})", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", type=Path, default=Path("data/test_manifest_v1.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("runs/EXP-20261213-02"))
    parser.add_argument("--net-g-frozen", type=Path, default=Path("weights/IPTalker_checkpoint.net_g.pth"))
    parser.add_argument("--v1-ckpt", type=Path, default=Path("checkpoints/pa_lora_iptalker_s456_ema.pth"))
    parser.add_argument("--arms", nargs="+", default=["A1_lip_cpam_smooth", "A1_A2_dyn_ref", "A1_A2_A3_local_paste"])
    parser.add_argument("--probe12", action="store_true", help="Run fast 12-clip diagnostic probe first")
    parser.add_argument("--skip-audits", action="store_true")
    parser.add_argument("--eval-bs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=456)
    args = parser.parse_args()

    entries = load_entries(args.manifest_path)
    if args.probe12:
        wanted = set(PROBE12_CLIP_IDS)
        entries = [e for e in entries if e["clip_id"] in wanted]
        sub_tag = "probe12"
    else:
        sub_tag = args.manifest_path.stem

    print(f"[{now_iso()}] Stage 1 [{sub_tag}] loaded {len(entries)} clips, arms={args.arms}", flush=True)
    res_dir = args.exp_dir / "results" / sub_tag
    res_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = args.exp_dir / "videos" / sub_tag

    if not args.skip_audits:
        lip_audit = audit_cpam_lip_leakage(entries)
        print(f"[{now_iso()}] CPAM lip-leakage audit: {lip_audit}", flush=True)
        front_audit = audit_real_frontal_leakage(entries, args.net_g_frozen, args.v1_ckpt, seed=args.seed)
        print(f"[{now_iso()}] Real-video frontal leakage audit: {front_audit}", flush=True)
        (res_dir / "stage1_frontend_audits.json").write_text(
            json.dumps({"cpam_lip_leakage": lip_audit, "real_frontal_leakage": front_audit}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    arm_cfgs = {
        "A1_lip_cpam_smooth": (True, False, False),
        "A1_A2_dyn_ref": (True, True, False),
        "A1_A2_A3_local_paste": (True, True, True),
    }
    for arm in args.arms:
        a1, a2, a3 = arm_cfgs[arm]
        infer_stage1_arm(
            arm_name=arm,
            entries=entries,
            net_g_frozen=args.net_g_frozen,
            lora_ckpt=args.v1_ckpt,
            out_dir=vid_dir,
            stats_path=res_dir / f"infer_stats_{arm}.json",
            use_a1_cpam_smooth_para=a1,
            use_a2_dyn_ref=a2,
            use_a3_local_paste=a3,
            eval_bs=args.eval_bs,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
