#!/usr/bin/env python3
"""Universal PA-LoRA v2 checkpoint evaluator & video generator:
- Mode 'val_fast': fast in-memory evaluation on val_ok (225) with strata tags (Stage 2 G2 & Stage 3 model selection)
- Mode 'infer_mp4': full pasted-back MP4 video generation on test_ok (200) / gt45_ext (48) (Stage 3 & Stage 4)
- Mode 'cross_audio': full pasted-back MP4 generation on cross_audio_40.json with mismatched driving audio (Stage 4)"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import pickle
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import mediapipe as mp_lib
import numpy as np
import torch

EXP26_REPRO = Path(__file__).resolve().parents[1] / "palora"
EXP_S1_REPRO = Path(__file__).resolve().parents[1] / "scripts" / "eval"
THIS_DIR = Path(__file__).resolve().parent
for _p in (EXP26_REPRO, EXP_S1_REPRO, THIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
sys.path.insert(0, str(THIS_DIR))

from run_exp01_full_ablation import (  # noqa: E402
    ALL_MOUTH_INDEX,
    IPTalker,
    MOUTH_LIP_INDEX,
    SyncNetPerception,
    build_pa_lora_model,
    hull_mask_binary,
    normalized_mouth_opening,
    ssim_patch,
    tenengrad,
)
from frontend_v2 import (  # noqa: E402
    compute_cpam_mask_v2,
    compute_smoothed_rigid_poses,
    extract_cheek_lab_stats,
    extract_ref_mouth_para_v2,
    flip_crop_and_lms,
    paste_back_crop_local_v2,
    select_dynamic_refs_sequence,
    smoothstep_np,
)
from model_v2 import (  # noqa: E402
    build_palora_v2_from_config,
    load_net_g_sd,
)
from train_pa_lora import compute_cheek_luma_u8  # noqa: E402

TZ_SH = timezone(timedelta(hours=8))
FOREHEAD_TOP_IDX = 10
CHIN_BOTTOM_IDX = 152


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(m)) < 4:
        return float("nan")
    aa, bb = a[m], b[m]
    if np.std(aa) < 1e-8 or np.std(bb) < 1e-8:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def extract_lip_norm_and_open(landmarks, width: int, height: int):
    open_v = normalized_mouth_opening(landmarks)
    pts = np.array([[landmarks[idx].x * width, landmarks[idx].y * height] for idx in MOUTH_LIP_INDEX], dtype=np.float64)
    pts_centered = pts - np.mean(pts, axis=0, keepdims=True)
    fh = math.hypot(
        (landmarks[FOREHEAD_TOP_IDX].x - landmarks[CHIN_BOTTOM_IDX].x) * width,
        (landmarks[FOREHEAD_TOP_IDX].y - landmarks[CHIN_BOTTOM_IDX].y) * height,
    )
    pts_norm = (pts_centered / max(fh, 1e-6)).astype(np.float32)
    return open_v, pts_norm


def _worker_gt_facemesh_clip(task: tuple) -> tuple[str, dict]:
    cid, cdir_str, usable_t = task
    cdir = Path(cdir_str)
    fm = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5,
    )
    per_t = {}
    try:
        for t in range(0, usable_t, 2):
            bgr = cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg"))
            if bgr is None:
                continue
            res = fm.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            if res.multi_face_landmarks:
                o_gt, p_gt = extract_lip_norm_and_open(res.multi_face_landmarks[0].landmark, 320, 416)
                per_t[t] = (float(o_gt), p_gt)
    finally:
        fm.close()
    return cid, per_t


def get_or_build_gt_facemesh_cache(val_entries: list[dict], cache_path: Path, workers: int = 6) -> dict:
    if cache_path.exists():
        with cache_path.open("rb") as f:
            return pickle.load(f)
    t0 = time.time()
    tasks = []
    for ent in val_entries:
        cdir = Path(ent["clip_dir"])
        ds = np.load(Path(ent["ds_npy_path"]))
        with np.load(cdir / "meta.npz") as meta:
            usable_t = min(int(meta["lms_crop"].shape[0]), int(ds.shape[0]), int(meta["yaws"].shape[0]))
        tasks.append((ent["clip_id"], str(cdir), usable_t))
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        pairs = pool.map(_worker_gt_facemesh_clip, tasks)
    cache = dict(pairs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(cache, f)
    print(f"[{now_iso()}] Built GT FaceMesh cache ({len(cache)} clips) in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return cache


_WORKER_FM = None


def _init_fm_worker():
    global _WORKER_FM
    _WORKER_FM = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5,
    )


def _worker_gn_facemesh_chunk(frames_rgb_list: list[np.ndarray]) -> list:
    global _WORKER_FM
    if _WORKER_FM is None:
        _init_fm_worker()
    out = []
    for im in frames_rgb_list:
        res = _WORKER_FM.process(im)
        if res.multi_face_landmarks:
            o_gn, p_gn = extract_lip_norm_and_open(res.multi_face_landmarks[0].landmark, 320, 416)
            out.append((float(o_gn), p_gn))
        else:
            out.append(None)
    return out


def load_v2_model(
    net_g_frozen: Path,
    ckpt_path: Path | None,
    use_ema: bool = False,
    tau0_override: float | None = None,
    tau1_override: float | None = None,
):
    if ckpt_path is None:
        bb = IPTalker(3, 15, 29).cuda()
        bb.load_state_dict(load_net_g_sd(net_g_frozen), strict=True)
        bb.eval()
        return bb, {"tau0": 12.0, "tau1": 40.0, "use_para": False, "use_cpam": False, "is_orig": True}

    payload = torch.load(ckpt_path, map_location="cpu")
    if "lora" in payload and "model_config" not in payload:
        # Legacy v1 checkpoint compatibility for apples-to-apples comparison
        model = build_pa_lora_model(net_g_frozen, rank=int(payload["rank"]), alpha=float(payload["alpha"]), gate_mode="smoothstep")
        model.load_lora_state_dict(payload["lora"])
        model.eval()
        return model, {"tau0": 12.0, "tau1": 40.0, "use_para": True, "use_cpam": True, "is_orig": False, "is_v1_legacy": True}
    cfg = dict(payload["model_config"])
    if tau0_override is not None:
        cfg["tau0"] = float(tau0_override)
    if tau1_override is not None:
        cfg["tau1"] = float(tau1_override)
    model = build_palora_v2_from_config(net_g_frozen, cfg)
    sd = payload["adapter_ema"] if (use_ema and payload.get("adapter_ema") is not None) else (payload.get("adapter") or payload["adapter_ema"])
    model.load_adapter_state_dict(sd)
    model.eval()
    meta_cfg = {
        **cfg,
        "use_para": bool(payload.get("use_para", True)),
        "use_cpam": bool(payload.get("use_cpam", True)),
        "is_orig": False,
    }
    return model, meta_cfg


@torch.no_grad()
def run_clip_crops_v2(
    model,
    meta_cfg: dict,
    cdir: Path,
    ds_arr: np.ndarray,
    usable_t: int,
    eval_bs: int = 16,
):
    with np.load(cdir / "meta.npz") as meta:
        raw_yaws = meta["yaws"][:usable_t].copy()
        raw_rolls = meta["rolls"][:usable_t].copy()
        lms_crop = meta["lms_crop"][:usable_t].copy()
        lms_orig = meta["lms_orig"][:usable_t].copy()
        crop_boxes = meta["crop_boxes"][:usable_t].copy()
        pad = int(meta["pad"])
        orig_wh = tuple(int(v) for v in meta["orig_wh"])

    yaws_use, _ = compute_smoothed_rigid_poses(lms_orig, orig_wh, raw_yaws, raw_rolls, smooth_win=5)
    crops_rgb01 = [
        cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        for t in range(usable_t)
    ]
    lab_stats = extract_cheek_lab_stats(crops_rgb01, lms_crop)
    dyn_refs_seq = select_dynamic_refs_sequence(yaws_use, lab_stats)
    mirrored_cache = {}
    ds_pad = np.pad(ds_arr[:usable_t], ((2, 2), (0, 0)), mode="edge")

    tau0 = float(meta_cfg["tau0"])
    tau1 = float(meta_cfg["tau1"])
    use_para = bool(meta_cfg["use_para"])
    use_cpam = bool(meta_cfg["use_cpam"])
    is_orig = bool(meta_cfg.get("is_orig", False))

    def get_ref(r_idx: int, mir: bool):
        if not mir:
            return crops_rgb01[r_idx], lms_crop[r_idx], abs(float(yaws_use[r_idx]))
        if r_idx not in mirrored_cache:
            mirrored_cache[r_idx] = flip_crop_and_lms(crops_rgb01[r_idx], lms_crop[r_idx])
        im_f, lm_f = mirrored_cache[r_idx]
        return im_f, lm_f, abs(float(yaws_use[r_idx]))

    from scipy.signal import medfilt
    raw_lumas = np.array([compute_cheek_luma_u8(crops_rgb01[t], lms_crop[t]) for t in range(usable_t)], dtype=np.float32)
    if usable_t >= 5:
        smooth_lumas = medfilt(raw_lumas, kernel_size=5).astype(np.float32)
    else:
        smooth_lumas = raw_lumas

    frame_inputs = []
    for t in range(usable_t):
        ay = abs(float(yaws_use[t]))
        luma = float(smooth_lumas[t])
        m_bin = compute_cpam_mask_v2(lms_crop[t], ay, tau0, tau1) if use_cpam else hull_mask_binary((416, 320), lms_crop[t, ALL_MOUTH_INDEX])
        masked = crops_rgb01[t].copy()
        masked[m_bin > 0] = 0.0

        r_imgs, r_ms = [], []
        for r_idx, mir in dyn_refs_seq[t]:
            r_img, r_lms, r_ay = get_ref(r_idx, mir)
            rm = extract_ref_mouth_para_v2(r_img, r_lms, r_ay, ay, tau0, tau1) if use_para else r_img[128:384, 32:288, :]
            r_imgs.append(r_img)
            r_ms.append(rm)
        frame_inputs.append((
            masked,
            m_bin.astype(np.float32)[..., None],
            np.concatenate(r_imgs, axis=2),
            np.stack(r_ms, axis=0),
            ds_pad[t:t + 5],
            ay,
            luma,
        ))

    gen_u8 = [None] * usable_t
    # Group exact zero-gate frames for true LoRA bypass speedup
    zero_ts, pos_ts = [], []
    if not is_orig and meta_cfg.get("app_mode") in ("coupled_pose", "soft_dark_pose"):
        d_ref = float(meta_cfg.get("dark_ref_l", 90.0))
        d_lo = float(meta_cfg.get("dark_lo", 10.0))
        d_hi = float(meta_cfg.get("dark_hi", 45.0))
        for t in range(usable_t):
            ay, luma = frame_inputs[t][5], frame_inputs[t][6]
            g_p = smoothstep_np(ay, tau0, tau1)
            if meta_cfg["app_mode"] == "coupled_pose":
                g_a = g_p
            else:
                g_d = smoothstep_np(d_ref - luma, d_lo, d_hi) * smoothstep_np(luma, 4.0, 12.0)
                g_a = max(g_p, g_d)
            if g_p <= 1e-6 and g_a <= 1e-6:
                zero_ts.append(t)
            else:
                pos_ts.append(t)
    else:
        pos_ts = list(range(usable_t))

    t_gpu0 = time.time()
    for group_ts in (zero_ts, pos_ts):
        for s in range(0, len(group_ts), eval_bs):
            sub_ts = group_ts[s:s + eval_bs]
            msk_t = torch.from_numpy(np.stack([frame_inputs[t][0] for t in sub_ts], 0)).permute(0, 3, 1, 2).float().cuda()
            mbin_t = torch.from_numpy(np.stack([frame_inputs[t][1] for t in sub_ts], 0)).permute(0, 3, 1, 2).float().cuda()
            ref_t = torch.from_numpy(np.stack([frame_inputs[t][2] for t in sub_ts], 0)).permute(0, 3, 1, 2).float().cuda()
            rm_t = torch.from_numpy(np.stack([frame_inputs[t][3] for t in sub_ts], 0)).permute(0, 1, 4, 2, 3).float().cuda()
            ds_t = torch.from_numpy(np.stack([frame_inputs[t][4] for t in sub_ts], 0)).permute(0, 2, 1).float().cuda()
            if is_orig:
                out = model(msk_t, ref_t, rm_t, ds_t)
            elif meta_cfg.get("is_v1_legacy"):
                ay_t = torch.tensor([frame_inputs[t][5] for t in sub_ts], dtype=torch.float32, device=msk_t.device)
                out = model(msk_t, ref_t, rm_t, ds_t, ay_t)
            else:
                ay_t = torch.tensor([frame_inputs[t][5] for t in sub_ts], dtype=torch.float32, device=msk_t.device)
                luma_t = torch.tensor([frame_inputs[t][6] for t in sub_ts], dtype=torch.float32, device=msk_t.device)
                out = model(msk_t, ref_t, rm_t, ds_t, ay_t, mask_bin=mbin_t, face_luma=luma_t)
            out_u8 = np.clip(np.rint(out.permute(0, 2, 3, 1).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            for i_l, t_o in enumerate(sub_ts):
                gen_u8[t_o] = out_u8[i_l]
    torch.cuda.synchronize()
    gpu_s = time.time() - t_gpu0
    return gen_u8, crops_rgb01, yaws_use, lms_crop, lms_orig, crop_boxes, pad, gpu_s, len(zero_ts)


def eval_val_fast(
    arm_name: str,
    val_entries: list[dict],
    net_g_frozen: Path,
    ckpt_path: Path | None,
    syncnet_ckpt: Path,
    strata: dict | None,
    out_json: Path,
    use_ema: bool = False,
    tau0_override: float | None = None,
    tau1_override: float | None = None,
    eval_bs: int = 16,
) -> dict:
    if out_json.exists():
        print(f"[{now_iso()}] Reusing cached val_fast eval: {out_json}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    t0 = time.time()
    gt_cache = get_or_build_gt_facemesh_cache(val_entries, out_json.parent / "gt_facemesh_cache.pkl", workers=6)
    fm_pool = mp.get_context("spawn").Pool(processes=6, initializer=_init_fm_worker)
    model, meta_cfg = load_v2_model(net_g_frozen, ckpt_path, use_ema=use_ema, tau0_override=tau0_override, tau1_override=tau1_override)
    sync_net = SyncNetPerception(str(syncnet_ckpt)).cuda().eval()

    # Verify bright-frontal identity (yaw=5, luma=120) against frozen backbone
    bb_ref = IPTalker(3, 15, 29).cuda()
    bb_ref.load_state_dict(load_net_g_sd(net_g_frozen), strict=True)
    bb_ref.eval()
    c0 = Path(val_entries[0]["clip_dir"])
    with np.load(c0 / "meta.npz") as m0:
        lm0 = m0["lms_crop"][0]
    im0 = cv2.cvtColor(cv2.imread(str(c0 / "face_crops" / "000000.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mk0 = im0.copy()
    mbin0 = hull_mask_binary((416, 320), lm0[ALL_MOUTH_INDEX])
    mk0[mbin0 > 0] = 0.0
    t_msk0 = torch.from_numpy(mk0).permute(2, 0, 1).unsqueeze(0).float().cuda()
    t_mbin0 = torch.from_numpy(mbin0.astype(np.float32)).unsqueeze(0).unsqueeze(0).cuda()
    t_ref0 = torch.from_numpy(np.concatenate([im0] * 5, axis=2)).permute(2, 0, 1).unsqueeze(0).float().cuda()
    t_rm0 = torch.from_numpy(np.stack([im0[128:384, 32:288, :]] * 5, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).float().cuda()
    t_ds0 = torch.zeros((1, 29, 5), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        ref_out = bb_ref(t_msk0, t_ref0, t_rm0, t_ds0)
        if meta_cfg.get("is_orig"):
            cur_out = model(t_msk0, t_ref0, t_rm0, t_ds0)
        elif meta_cfg.get("is_v1_legacy"):
            cur_out = model(t_msk0, t_ref0, t_rm0, t_ds0, torch.tensor([5.0], device="cuda"))
        else:
            cur_out = model(t_msk0, t_ref0, t_rm0, t_ds0, torch.tensor([5.0], device="cuda"), mask_bin=t_mbin0, face_luma=torch.tensor([120.0], device="cuda"))
        bright_frontal_max_diff = float(torch.max(torch.abs(cur_out - ref_out)).item())
    del bb_ref, t_msk0, t_mbin0, t_ref0, t_rm0, t_ds0, ref_out, cur_out

    rows = []
    total_gpu_s = 0.0
    total_frames = 0
    total_bypass = 0
    try:
        for idx, ent in enumerate(val_entries):
            cid = ent["clip_id"]
            cdir = Path(ent["clip_dir"])
            ds = np.load(Path(ent["ds_npy_path"]))
            with np.load(cdir / "meta.npz") as meta:
                usable_t = min(int(meta["lms_crop"].shape[0]), int(ds.shape[0]), int(meta["yaws"].shape[0]))
            gen_u8, crops_rgb01, yaws_use, lms_crop, _, _, _, gpu_s, n_byp = run_clip_crops_v2(
                model, meta_cfg, cdir, ds, usable_t, eval_bs=eval_bs
            )
            total_gpu_s += gpu_s
            total_frames += usable_t
            total_bypass += n_byp

            gt_opens, gn_opens, lmd_list = [], [], []
            l1_list, ssim_list, psnr_list, ten_ratios = [], [], [], []
            gt_diffs, gn_diffs = [], []
            prev_gt_m, prev_gn_m = None, None

            even_ts = [t for t in range(0, usable_t, 2)]
            valid_even_idxs = [i for i, t in enumerate(even_ts) if gt_cache.get(cid, {}).get(t) is not None]
            gn_frames_to_eval = [gen_u8[even_ts[i]] for i in valid_even_idxs]
            gn_fm_results = {}
            if gn_frames_to_eval:
                n_chunks = min(6, len(gn_frames_to_eval))
                chunk_sz = (len(gn_frames_to_eval) + n_chunks - 1) // n_chunks
                chunks = [gn_frames_to_eval[k:k + chunk_sz] for k in range(0, len(gn_frames_to_eval), chunk_sz)]
                flat_res = [item for sub in fm_pool.map(_worker_gn_facemesh_chunk, chunks) for item in sub]
                for i_v, r_item in zip(valid_even_idxs, flat_res):
                    gn_fm_results[even_ts[i_v]] = r_item

            for t in range(usable_t):
                gt_c = np.clip(np.rint(crops_rgb01[t] * 255.0), 0, 255).astype(np.uint8)
                gn_c = gen_u8[t]
                pts = lms_crop[t, MOUTH_LIP_INDEX, :]
                mx0 = max(0, int(np.min(pts[:, 0])) - 20)
                mx1 = min(320, int(np.max(pts[:, 0])) + 20)
                my0 = max(0, int(np.min(pts[:, 1])) - 20)
                my1 = min(416, int(np.max(pts[:, 1])) + 20)
                if mx1 - mx0 < 16 or my1 - my0 < 16:
                    mx0, mx1, my0, my1 = 96, 224, 192, 320
                gt_m, gn_m = gt_c[my0:my1, mx0:mx1], gn_c[my0:my1, mx0:mx1]
                diff_m = np.abs(gn_m.astype(np.float64) - gt_m.astype(np.float64))
                l1_list.append(float(np.mean(diff_m)))
                mse = float(np.mean(diff_m * diff_m))
                psnr_list.append(10.0 * math.log10((255.0 * 255.0) / max(mse, 1e-12)))
                gt_g = cv2.cvtColor(gt_m, cv2.COLOR_RGB2GRAY)
                gn_g = cv2.cvtColor(gn_m, cv2.COLOR_RGB2GRAY)
                ssim_list.append(ssim_patch(gn_g, gt_g))
                t_gt = tenengrad(gt_g)
                if t_gt > 1e-6:
                    ten_ratios.append(tenengrad(gn_g) / t_gt)
                if prev_gt_m is not None and prev_gt_m.shape == gt_m.shape:
                    gt_diffs.append(float(np.mean(np.abs(gt_m.astype(np.float64) - prev_gt_m.astype(np.float64)))))
                    gn_diffs.append(float(np.mean(np.abs(gn_m.astype(np.float64) - prev_gn_m.astype(np.float64)))))
                prev_gt_m, prev_gn_m = gt_m, gn_m

                if t % 2 == 0:
                    gt_item = gt_cache.get(cid, {}).get(t)
                    gn_item = gn_fm_results.get(t)
                    if gt_item is not None and gn_item is not None:
                        o_gt, p_gt = gt_item
                        o_gn, p_gn = gn_item
                        gt_opens.append(o_gt)
                        gn_opens.append(o_gn)
                        lmd_list.append(float(np.mean(np.linalg.norm(p_gn - p_gt, axis=1))))
                    else:
                        gt_opens.append(float("nan"))
                        gn_opens.append(float("nan"))

            gt_o = np.asarray(gt_opens, dtype=np.float64)
            gn_o = np.asarray(gn_opens, dtype=np.float64)
            v_m = np.isfinite(gt_o) & np.isfinite(gn_o)
            open_mae = float(np.mean(np.abs(gn_o[v_m] - gt_o[v_m]))) if np.any(v_m) else float("nan")
            open_r = safe_pearson(gt_o, gn_o)
            vel_r = safe_pearson(np.diff(gt_o), np.diff(gn_o))
            lmd_norm = float(np.mean(lmd_list)) if lmd_list else float("nan")
            tdr = float(np.mean(gn_diffs) / max(1e-6, np.mean(gt_diffs))) if gt_diffs else float("nan")

            sync_scores = []
            win_starts = list(range(0, usable_t - 8, 5))
            if win_starts:
                with torch.no_grad():
                    clips_b = np.stack([
                        np.stack([gen_u8[k][128:384, 32:288, :].astype(np.float32) / 255.0 for k in range(s + 2, s + 7)], axis=0)
                        for s in win_starts
                    ], axis=0)  # (W, 5, 256, 256, 3)
                    ds_b = np.stack([ds[s:s + 9] for s in win_starts], axis=0)  # (W, 9, 29)
                    for b0 in range(0, len(win_starts), 16):
                        c_t = torch.from_numpy(clips_b[b0:b0 + 16]).permute(0, 1, 4, 2, 3).reshape(-1, 15, 256, 256).float().cuda()
                        d_t = torch.from_numpy(ds_b[b0:b0 + 16]).permute(0, 2, 1).float().cuda()
                        sc_v = sync_net(c_t, d_t).view(-1).cpu().numpy()
                        for sc in sc_v:
                            if math.isfinite(float(sc)):
                                sync_scores.append(float(sc))

            tag_info = strata["tags_by_clip"].get(cid, {}) if strata else {}
            rows.append({
                "clip_id": cid,
                "bucket": ent["angle_bucket_p90"],
                "source": ent["source"],
                "in_probe_val": bool(ent.get("in_probe_val", False)),
                "tags": {
                    "active_speech": bool(tag_info.get("active_speech", False)),
                    "low_light": bool(tag_info.get("low_light", False)),
                    "dynamic_turn": bool(tag_info.get("dynamic_turn", False)),
                    "cross_zero_swing": bool(tag_info.get("cross_zero_swing", False)),
                },
                "open_mae": round(open_mae, 5) if math.isfinite(open_mae) else None,
                "lmd_norm": round(lmd_norm, 5) if math.isfinite(lmd_norm) else None,
                "open_r": round(open_r, 5) if math.isfinite(open_r) else None,
                "vel_r": round(vel_r, 5) if math.isfinite(vel_r) else None,
                "tenengrad": round(float(np.mean(ten_ratios)), 5) if ten_ratios else None,
                "mouth_l1": round(float(np.mean(l1_list)), 4),
                "mouth_ssim": round(float(np.mean(ssim_list)), 5),
                "mouth_psnr": round(float(np.mean(psnr_list)), 4),
                "tdr": round(tdr, 4) if math.isfinite(tdr) else None,
                "syncnet": round(float(np.mean(sync_scores)), 5) if sync_scores else None,
            })
            if (idx + 1) % 50 == 0 or (idx + 1) == len(val_entries):
                print(f"[{now_iso()}] [val_fast:{arm_name}] {idx + 1}/{len(val_entries)} done", flush=True)
    finally:
        fm_pool.close()
        fm_pool.join()
        del model, sync_net
        gc.collect()
        torch.cuda.empty_cache()

    def agg(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0}
        out = {"n": len(sub)}
        for k in ("open_mae", "lmd_norm", "open_r", "vel_r", "tenengrad", "mouth_l1", "mouth_ssim", "mouth_psnr", "tdr", "syncnet"):
            vals = [r[k] for r in sub if r[k] is not None and math.isfinite(r[k])]
            out[k] = round(float(np.mean(vals)), 5) if vals else None
        return out

    res = {
        "arm": arm_name,
        "ckpt_path": str(ckpt_path) if ckpt_path else "frozen_orig",
        "use_ema": use_ema,
        "bright_frontal_max_diff": round(bright_frontal_max_diff, 7),
        "elapsed_seconds": round(time.time() - t0, 2),
        "gpu_fps": round(total_frames / max(1e-6, total_gpu_s), 2),
        "bypassed_frames": total_bypass,
        "total_frames": total_frames,
        "overall_celebvhq": agg([r for r in rows if r["source"] == "celebvhq"]),
        "gt_45": agg([r for r in rows if r["bucket"] == "gt_45"]),
        "gt_45_active": agg([r for r in rows if r["bucket"] == "gt_45" and r["tags"]["active_speech"]]),
        "gt_30_active": agg([r for r in rows if r["bucket"] in ("gt_45", "30_45") and r["tags"]["active_speech"]]),
        "30_45": agg([r for r in rows if r["bucket"] == "30_45"]),
        "15_30": agg([r for r in rows if r["bucket"] == "15_30"]),
        "le_15": agg([r for r in rows if r["bucket"] == "le_15"]),
        "hdtf_frontal": agg([r for r in rows if r["source"] == "hdtf"]),
        "low_light": agg([r for r in rows if r["source"] == "celebvhq" and r["tags"]["low_light"]]),
        "dynamic_turn": agg([r for r in rows if r["source"] == "celebvhq" and r["tags"]["dynamic_turn"]]),
        "per_clip": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[{now_iso()}] Finished val_fast [{arm_name}] bright_diff={bright_frontal_max_diff:.6f} "
        f"gt45={res['gt_45']} | gt30_act={res['gt_30_active']} | dark={res['low_light']} | hdtf={res['hdtf_frontal']}",
        flush=True,
    )
    return res


def infer_mp4_batch(
    arm_name: str,
    items: list[dict],
    mode: str,
    net_g_frozen: Path,
    ckpt_path: Path | None,
    out_vid_dir: Path,
    stats_path: Path,
    use_ema: bool = False,
    tau0_override: float | None = None,
    tau1_override: float | None = None,
    eval_bs: int = 16,
) -> dict:
    t0 = time.time()
    out_vid_dir.mkdir(parents=True, exist_ok=True)
    model, meta_cfg = load_v2_model(net_g_frozen, ckpt_path, use_ema=use_ema, tau0_override=tau0_override, tau1_override=tau1_override)
    tau0, tau1 = float(meta_cfg["tau0"]), float(meta_cfg["tau1"])

    total_gpu_s = 0.0
    total_frames = 0
    total_bypass = 0
    done = 0
    try:
        for idx, item in enumerate(items):
            if mode == "cross_audio":
                out_id = item["pair_id"]
                cdir = Path(item["target_clip_dir"])
                wav_p = Path(item["audio_wav_path"])
                ds_p = Path(item["audio_ds_npy_path"])
                usable_t = int(item["usable_t"])
            else:
                out_id = item["clip_id"]
                cdir = Path(item["clip_dir"])
                wav_p = Path(item["wav_path"])
                ds_p = Path(item["ds_npy_path"])
                with np.load(cdir / "meta.npz") as m:
                    usable_t = min(int(m["lms_crop"].shape[0]), int(np.load(ds_p).shape[0]), int(m["yaws"].shape[0]))

            out_mp4 = out_vid_dir / f"{out_id}.mp4"
            if out_mp4.exists() and out_mp4.stat().st_size > 1024:
                done += 1
                continue

            ds_arr = np.load(ds_p)
            gen_u8, _, yaws_use, _, lms_orig, crop_boxes, pad, gpu_s, n_byp = run_clip_crops_v2(
                model, meta_cfg, cdir, ds_arr, usable_t, eval_bs=eval_bs
            )
            total_gpu_s += gpu_s
            total_frames += usable_t
            total_bypass += n_byp

            tmp_raw = out_mp4.with_suffix(".raw.mp4")
            first_gt = cv2.imread(str(cdir / "frames_full" / "000000.jpg"))
            fh, fw = first_gt.shape[:2]
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{fw}x{fh}", "-r", "25", "-i", "pipe:0",
                "-i", str(wav_p),
                "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k", "-frames:v", str(usable_t),
                str(tmp_raw),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                for t in range(usable_t):
                    full_gt = first_gt if t == 0 else cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg"))
                    full_gen = paste_back_crop_local_v2(full_gt, gen_u8[t], lms_orig[t], crop_boxes[t], pad, abs(float(yaws_use[t])), tau0, tau1)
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
            done += 1
            if (idx + 1) % 25 == 0 or (idx + 1) == len(items):
                print(f"[{now_iso()}] [{mode}:{arm_name}] {idx + 1}/{len(items)} done", flush=True)
    finally:
        peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "arm": arm_name,
        "mode": mode,
        "completed": done,
        "total_frames": total_frames,
        "bypassed_frames": total_bypass,
        "elapsed_seconds": round(time.time() - t0, 2),
        "gpu_backbone_seconds": round(total_gpu_s, 2),
        "gpu_fps": round(total_frames / max(1e-6, total_gpu_s), 2) if total_gpu_s > 0 else None,
        "peak_vram_allocated_mib": peak_alloc,
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["val_fast", "infer_mp4", "cross_audio"], required=True)
    parser.add_argument("--arm-name", type=str, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--tau0-override", type=float, default=None)
    parser.add_argument("--tau1-override", type=float, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split-key", type=str, default="val_ok")
    parser.add_argument("--strata-json", type=Path, default=Path("manifests/eval_strata_tags_v2.json"))
    parser.add_argument("--net-g-frozen", type=Path, default=Path("weights/IPTalker_checkpoint.net_g.pth"))
    parser.add_argument("--syncnet-ckpt", type=Path, default=Path("weights/syncnet_256mouth.pth"))
    parser.add_argument("--out-path", type=Path, required=True, help="JSON path for val_fast, or video output dir for infer_mp4/cross_audio")
    parser.add_argument("--stats-path", type=Path, default=None)
    parser.add_argument("--eval-bs", type=int, default=16)
    args = parser.parse_args()

    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.mode == "val_fast":
        strata = json.loads(args.strata_json.read_text(encoding="utf-8")) if args.strata_json.exists() else None
        eval_val_fast(
            args.arm_name, man[args.split_key], args.net_g_frozen, args.ckpt,
            args.syncnet_ckpt, strata, args.out_path,
            use_ema=args.use_ema, tau0_override=args.tau0_override, tau1_override=args.tau1_override,
            eval_bs=args.eval_bs,
        )
    elif args.mode == "cross_audio":
        st_p = args.stats_path or (args.out_path.parent / f"infer_stats_{args.arm_name}.json")
        infer_mp4_batch(
            args.arm_name, man["pairs"], "cross_audio", args.net_g_frozen, args.ckpt,
            args.out_path, st_p, use_ema=args.use_ema,
            tau0_override=args.tau0_override, tau1_override=args.tau1_override, eval_bs=args.eval_bs,
        )
    else:
        st_p = args.stats_path or (args.out_path.parent / f"infer_stats_{args.arm_name}.json")
        infer_mp4_batch(
            args.arm_name, man[args.split_key], "infer_mp4", args.net_g_frozen, args.ckpt,
            args.out_path, st_p, use_ema=args.use_ema,
            tau0_override=args.tau0_override, tau1_override=args.tau1_override, eval_bs=args.eval_bs,
        )


if __name__ == "__main__":
    main()
