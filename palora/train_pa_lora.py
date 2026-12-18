#!/usr/bin/env python3
"""EXP-20261213-03 Stage 2 & Stage 3: PA-LoRA v2 Training Runner
Supports all 5 causal ablation arms (B0, B1, B2a, B2b, B3), multi-seed runs,
5-point OFAT +/-5 deg gate threshold sensitivity, and PARA/CPAM decoupling."""

from __future__ import annotations

import os
import argparse
import gc
import json
import math
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

UPSTREAM_DIR = Path(os.environ.get("IPTALKER_DIR", "third_party/IPTalker"))
EXP26_REPRO = Path(__file__).resolve().parents[1] / "palora"
EXP_S1_REPRO = Path(__file__).resolve().parents[1] / "scripts" / "eval"
THIS_DIR = Path(__file__).resolve().parent
# Put THIS_DIR before EXP_S1_REPRO so EXP-20261213-03 uses its own polished frontend_v2.py
for _p in (UPSTREAM_DIR, EXP26_REPRO, EXP_S1_REPRO, THIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
sys.path.insert(0, str(THIS_DIR))

from model.Discriminator import Discriminator  # noqa: E402
from model.IPTalker import IPTalker  # noqa: E402
from model.Syncnet import SyncNetPerception  # noqa: E402
from utils.training_utils import GANLoss  # noqa: E402
from run_exp01_full_ablation import (  # noqa: E402
    MOUTH_LIP_INDEX,
    PureVgg19,
    compute_lr_mult,
    hull_mask_binary,
    ALL_MOUTH_INDEX,
    set_requires_grad,
    strip_module_prefix,
)
from frontend_v2 import (  # noqa: E402
    CHEEK_ILLUM_IDS,
    compute_cpam_mask_v2,
    compute_smoothed_rigid_poses,
    extract_ref_mouth_para_v2,
    smoothstep_np,
)
from model_v2 import (  # noqa: E402
    AdapterEMA,
    PALoRAv2IPTalker,
)

TZ_SH = timezone(timedelta(hours=8))


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def compute_cheek_luma_u8(rgb01: np.ndarray, lms_320x416: np.ndarray) -> float:
    """Fast scalar grayscale brightness (0..255) over unmasked upper-cheek/nose anchor patches."""
    pts = np.rint(lms_320x416[CHEEK_ILLUM_IDS, :]).astype(np.int32)
    xs = np.clip(pts[:, 0], 3, 316)
    ys = np.clip(pts[:, 1], 3, 412)
    # ITU-R BT.601 luma on RGB01
    vals = []
    for x, y in zip(xs, ys):
        patch = rgb01[y - 3:y + 4, x - 3:x + 4, :]
        luma = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        vals.append(float(np.mean(luma)))
    return float(np.mean(vals)) * 255.0


def pick_pose_matched_five_refs(
    signed_yaws: np.ndarray,
    usable_t: int,
    exclude_range: tuple[int, int],
    target_yaw: float,
    rng: random.Random,
) -> list[int]:
    """Pose-aware training reference sampling excluding [ex_s, ex_e) to match Pillar A inference."""
    ex_s, ex_e = exclude_range
    cands = [i for i in range(usable_t) if not (ex_s <= i < ex_e)]
    if len(cands) < 5:
        cands = list(range(usable_t))
    # Add small jitter (+/- 6 deg) for training diversity while preferring same-sign matching pose
    scored = [(abs(float(signed_yaws[i]) - target_yaw) + rng.uniform(0.0, 8.0), i) for i in cands]
    scored.sort(key=lambda x: x[0])
    picked = []
    for _, idx in scored:
        if all(abs(idx - p) >= 4 for p in picked):
            picked.append(idx)
            if len(picked) == 5:
                return picked
    for _, idx in scored:
        if idx not in picked:
            picked.append(idx)
            if len(picked) == 5:
                return picked
    while len(picked) < 5:
        picked.append(rng.choice(cands))
    return picked


class PALoRAv2TrainDataset(Dataset):
    def __init__(
        self,
        entries: list[dict],
        tau0: float = 12.0,
        tau1: float = 40.0,
        use_para: bool = True,
        use_cpam: bool = True,
        seed: int = 456,
    ):
        self.entries = entries
        self.tau0 = float(tau0)
        self.tau1 = float(tau1)
        self.use_para = bool(use_para)
        self.use_cpam = bool(use_cpam)
        self.rng = random.Random(seed)
        self.cache = {}
        for idx, ent in enumerate(entries):
            cdir = Path(ent["clip_dir"])
            meta = np.load(cdir / "meta.npz")
            ds = np.load(Path(ent["ds_npy_path"]))
            usable_t = min(int(meta["lms_crop"].shape[0]), int(ds.shape[0]), int(meta["yaws"].shape[0]))
            yaws_sm, _ = compute_smoothed_rigid_poses(
                meta["lms_orig"][:usable_t],
                tuple(int(v) for v in meta["orig_wh"]),
                meta["yaws"][:usable_t],
                meta["rolls"][:usable_t],
                smooth_win=5,
            )
            self.cache[idx] = {
                "cdir": cdir,
                "lms_crop": meta["lms_crop"][:usable_t].copy(),
                "yaws": yaws_sm,
                "ds": ds[:usable_t].copy(),
                "usable_t": usable_t,
            }

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int):
        info = self.cache[index]
        cdir = info["cdir"]
        usable_t = info["usable_t"]
        lms_crop = info["lms_crop"]
        yaws = info["yaws"]
        ds = info["ds"]

        do_flip = (self.rng.randint(0, 1) == 1)
        start = self.rng.randint(0, usable_t - 9)
        target_ts = list(range(start + 2, start + 7))
        med_yaw = float(np.median(yaws[target_ts]))
        med_abs_yaw = abs(med_yaw)
        ref_indices = pick_pose_matched_five_refs(yaws, usable_t, (start, start + 9), med_yaw, self.rng)

        ref_imgs, ref_mouths = [], []
        for r_idx in ref_indices:
            bgr = cv2.imread(str(cdir / "face_crops" / f"{r_idx:06d}.jpg"))
            rgb01 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            if self.use_para:
                rm = extract_ref_mouth_para_v2(rgb01, lms_crop[r_idx], abs(float(yaws[r_idx])), med_abs_yaw, self.tau0, self.tau1)
            else:
                rm = rgb01[128:384, 32:288, :]
            ref_imgs.append(rgb01)
            ref_mouths.append(rm)
        ref_cat = np.concatenate(ref_imgs, axis=2)  # (416, 320, 15)
        ref_mouth_stack = np.stack(ref_mouths, axis=0)  # (5, 256, 256, 3)

        src_list, msk_list, mbin_list, ds_list, ay_list, luma_list = [], [], [], [], [], []
        lip_centers = []
        for t in target_ts:
            bgr = cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg"))
            rgb01 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ay = abs(float(yaws[t]))
            if self.use_cpam:
                m_bin = compute_cpam_mask_v2(lms_crop[t], ay, self.tau0, self.tau1)
            else:
                m_bin = hull_mask_binary((416, 320), lms_crop[t, ALL_MOUTH_INDEX])
            masked = rgb01.copy()
            masked[m_bin > 0] = 0.0

            src_list.append(rgb01)
            msk_list.append(masked)
            mbin_list.append(m_bin.astype(np.float32)[..., None])
            ds_list.append(ds[t - 2:t + 3])
            ay_list.append(ay)
            luma_list.append(compute_cheek_luma_u8(rgb01, lms_crop[t]))
            pts = lms_crop[t, MOUTH_LIP_INDEX, :]
            lip_centers.append([float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))])

        lip_c = np.mean(np.asarray(lip_centers, dtype=np.float32), axis=0)  # (2,) [cx, cy]

        t_src = torch.from_numpy(np.stack(src_list, 0)).float().permute(0, 3, 1, 2)
        t_msk = torch.from_numpy(np.stack(msk_list, 0)).float().permute(0, 3, 1, 2)
        t_mbin = torch.from_numpy(np.stack(mbin_list, 0)).float().permute(0, 3, 1, 2)
        t_ref = torch.from_numpy(np.broadcast_to(ref_cat[None, ...], (5, 416, 320, 15)).copy()).float().permute(0, 3, 1, 2)
        t_rm = torch.from_numpy(np.broadcast_to(ref_mouth_stack[None, ...], (5, 5, 256, 256, 3)).copy()).float().permute(0, 1, 4, 2, 3)
        t_dsc = torch.from_numpy(np.stack(ds_list, 0)).float().permute(0, 2, 1)
        t_dsf = torch.from_numpy(ds[start:start + 9]).float().permute(1, 0)
        t_ay = torch.tensor(ay_list, dtype=torch.float32)
        t_luma = torch.tensor(luma_list, dtype=torch.float32)

        if do_flip:
            t_src = torch.flip(t_src, [3])
            t_msk = torch.flip(t_msk, [3])
            t_mbin = torch.flip(t_mbin, [3])
            t_ref = torch.flip(t_ref, [3])
            t_rm = torch.flip(t_rm, [4])
            lip_c[0] = 319.0 - lip_c[0]

        t_lip_c = torch.from_numpy(lip_c).float()
        return t_src, t_msk, t_mbin, t_ref, t_rm, t_dsc, t_dsf, t_ay, t_luma, t_lip_c


def build_v2_sampler(entries: list[dict], total_samples: int, include_le15: bool, seed: int) -> WeightedRandomSampler:
    if include_le15:
        targets = {"gt_45": 0.40, "30_45": 0.35, "15_30": 0.15, "le_15": 0.10}
    else:
        targets = {"gt_45": 0.45, "30_45": 0.40, "15_30": 0.15, "le_15": 0.00}
    counts: dict[str, int] = {}
    for e in entries:
        b = e["angle_bucket_p90"]
        counts[b] = counts.get(b, 0) + 1
    weights = [
        (targets.get(e["angle_bucket_p90"], 0.0) / max(1, counts.get(e["angle_bucket_p90"], 1)))
        for e in entries
    ]
    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(weights=weights, num_samples=total_samples, replacement=True, generator=gen)


def extract_para_sync_mouth_batch(
    fake_15ch: torch.Tensor,
    lip_centers: torch.Tensor,
    abs_yaws_clip: torch.Tensor,
    tau0: float,
    tau1: float,
) -> torch.Tensor:
    """Differentiable PARA-aligned 256x256 mouth crop via F.grid_sample for SyncNetPerception."""
    B, _, H, W = fake_15ch.shape  # H=416, W=320
    device = fake_15ch.device
    u = torch.clamp((abs_yaws_clip - tau0) / max(1e-6, tau1 - tau0), 0.0, 1.0)
    w = (u * u * (3.0 - 2.0 * u)).view(B, 1)

    default_c = torch.tensor([160.0, 256.0], device=device, dtype=torch.float32).view(1, 2)
    centers = (1.0 - w) * default_c + w * lip_centers  # (B, 2) in pixel coords

    # Build 256x256 pixel grid around (cx, cy) normalized to [-1, 1] for align_corners=False
    offs = torch.arange(-128, 128, device=device, dtype=torch.float32) + 0.5  # (256,)
    gy, gx = torch.meshgrid(offs, offs, indexing="ij")  # (256, 256)
    xs = centers[:, 0].view(B, 1, 1) + gx.unsqueeze(0)
    ys = centers[:, 1].view(B, 1, 1) + gy.unsqueeze(0)
    grid_x = (xs / (W * 0.5)) - 1.0
    grid_y = (ys / (H * 0.5)) - 1.0
    grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, 256, 256, 2)
    return F.grid_sample(fake_15ch, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def rgb_to_ycbcr_loss(fake: torch.Tensor, real: torch.Tensor, mask_bin: torch.Tensor) -> torch.Tensor:
    """Differentiable masked mouth-ROI luminance + chroma (YCbCr) L1 loss preserving lipstick & dark tones."""
    # fake, real: (N, 3, H, W) in [0, 1]; mask_bin: (N, 1, H, W)
    def to_ycc(x: torch.Tensor) -> torch.Tensor:
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 0.5 * r - 0.418688 * g - 0.081312 * b
        return torch.cat([y, cb * 2.0, cr * 2.0], dim=1)

    diff = torch.abs(to_ycc(fake) - to_ycc(real)) * mask_bin
    denom = torch.clamp(mask_bin.sum() * 3.0, min=1.0)
    return diff.sum() / denom


ARM_PRESETS = {
    "B0_v1_clean_data": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=8, alpha_app=16.0,
        freeze_audio=True, freeze_token_transformer=True, use_mask4=False,
        app_mode="coupled_pose", use_para_sync=False, lambda_sync=0.1,
        use_roi_lab=False, lambda_lab=0.0, lambda_anchor=0.0,
        include_le15=False, use_ema=False, min_lr_d=0.1,
    ),
    "B1_para_sync_mask4": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=8, alpha_app=16.0,
        freeze_audio=True, freeze_token_transformer=True, use_mask4=True,
        app_mode="coupled_pose", use_para_sync=True, lambda_sync=0.35,
        use_roi_lab=True, lambda_lab=1.5, lambda_anchor=0.0,
        include_le15=False, use_ema=True, min_lr_d=0.3,
    ),
    "B2a_decoupled_all_yaw": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=True, use_mask4=True,
        app_mode="all_yaw", use_para_sync=True, lambda_sync=0.35,
        use_roi_lab=True, lambda_lab=1.5, lambda_anchor=2.0,
        include_le15=True, use_ema=True, min_lr_d=0.3,
    ),
    "B2b_decoupled_soft_gate": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=True, use_mask4=True,
        app_mode="soft_dark_pose", use_para_sync=True, lambda_sync=0.35,
        use_roi_lab=True, lambda_lab=1.5, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.3,
    ),
    "B2b_v2_balanced": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=True, use_mask4=True,
        app_mode="soft_dark_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.2,
    ),
    "B3_token_gated_soft": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=False, use_mask4=True,
        app_mode="soft_dark_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.2,
    ),
    "B3_token_gated_all_yaw": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=False, use_mask4=True,
        app_mode="all_yaw", use_para_sync=True, lambda_sync=0.35,
        use_roi_lab=True, lambda_lab=1.5, lambda_anchor=2.0,
        include_le15=True, use_ema=True, min_lr_d=0.3,
    ),
    # Stage 3 ablation variants (matched to B2b_v2_balanced)
    "S3_wo_audio_freeze": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=False, freeze_token_transformer=True, use_mask4=True,
        app_mode="soft_dark_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.2,
    ),
    "S3_wo_app_decouple": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=8, alpha_app=16.0,
        freeze_audio=True, freeze_token_transformer=True, use_mask4=True,
        app_mode="coupled_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=False, use_ema=True, min_lr_d=0.2,
    ),
}


def train_arm(
    arm_name: str,
    preset: dict,
    entries: list[dict],
    models_ckpt: Path,
    syncnet_ckpt: Path,
    ckpt_dir: Path,
    steps: int = 600,
    const_steps: int = 600,
    batch_size: int = 1,
    grad_accum: int = 2,
    lr_g: float = 2e-4,
    lr_d: float = 5e-5,
    tau0: float = 12.0,
    tau1: float = 40.0,
    use_para: bool = True,
    use_cpam: bool = True,
    seed: int = 456,
    log_every: int = 25,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    final_ckpt = ckpt_dir / f"step_{steps:04d}.pth"
    if final_ckpt.exists() and (ckpt_dir / "train_summary.json").exists():
        print(f"[{now_iso()}] [{arm_name}] Already trained ({final_ckpt}), skipping.", flush=True)
        return json.loads((ckpt_dir / "train_summary.json").read_text(encoding="utf-8"))

    dataset = PALoRAv2TrainDataset(entries, tau0=tau0, tau1=tau1, use_para=use_para, use_cpam=use_cpam, seed=seed)
    sampler = build_v2_sampler(entries, total_samples=steps * batch_size * grad_accum, include_le15=preset["include_le15"], seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    ckpt = torch.load(models_ckpt, map_location="cpu")
    sd = ckpt["state_dict"]
    backbone = IPTalker(3, 15, 29)
    backbone.load_state_dict(strip_module_prefix(sd["net_g"]), strict=True)

    model = PALoRAv2IPTalker(
        backbone,
        rank_pose=preset["rank_pose"],
        alpha_pose=preset["alpha_pose"],
        rank_app=preset["rank_app"],
        alpha_app=preset["alpha_app"],
        tau0=tau0,
        tau1=tau1,
        freeze_audio=preset["freeze_audio"],
        freeze_token_transformer=preset["freeze_token_transformer"],
        use_mask4=preset["use_mask4"],
        app_mode=preset["app_mode"],
        dark_ref_l=preset.get("dark_ref_l", 90.0),
    ).cuda()

    net_dI = Discriminator(3, 64, 4, 256).cuda()
    net_dV = Discriminator(15, 64, 4, 256).cuda()
    net_dI.load_state_dict(strip_module_prefix(sd["net_dI"]), strict=True)
    net_dV.load_state_dict(strip_module_prefix(sd["net_dV"]), strict=True)

    net_vgg = PureVgg19().cuda().eval()
    net_lipsync = SyncNetPerception(str(syncnet_ckpt)).cuda().eval()

    init_bb_sd = {k: v.clone() for k, v in model.frozen_backbone_state_dict().items()}
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)

    ema = AdapterEMA(model, decay=0.985, warmup_steps=steps // 2) if preset["use_ema"] else None
    criterion_gan = GANLoss().cuda()
    criterion_l1 = nn.L1Loss().cuda()
    criterion_mse = nn.MSELoss().cuda()

    opt_g = optim.AdamW(trainable_params, lr=lr_g)
    opt_dI = optim.AdamW(net_dI.parameters(), lr=lr_d)
    opt_dV = optim.AdamW(net_dV.parameters(), lr=lr_d)

    real_tensor = torch.tensor(1.0).cuda()
    model.train()
    net_dI.train()
    net_dV.train()

    n_pose_l = len(model.wrapped_layers["pose"])
    n_app_l = len(model.wrapped_layers["app"])
    print(
        f"[{now_iso()}] [{arm_name}] seed={seed} tau=[{tau0},{tau1}] app_mode={preset['app_mode']} "
        f"pose_layers={n_pose_l} app_layers={n_app_l} mask4={preset['use_mask4']} "
        f"trainable={trainable_count:,} ({100.0 * trainable_count / model.backbone_params_count:.3f}%) steps={steps}",
        flush=True,
    )

    step_num = 0
    accum_idx = 0
    acc = {"loss_g": 0.0, "loss_perc": 0.0, "loss_sync": 0.0, "loss_lab": 0.0, "loss_anchor": 0.0, "loss_dI": 0.0, "loss_dV": 0.0}
    history = []
    opt_g.zero_grad(set_to_none=True)
    opt_dI.zero_grad(set_to_none=True)
    opt_dV.zero_grad(set_to_none=True)

    for data in loader:
        src, msk, mbin, ref, rm, dsc, dsf, ay_v, luma_v, lip_c = data
        B = src.shape[0]
        src = src.reshape(B * 5, 3, 416, 320).cuda(non_blocking=True)
        msk = msk.reshape(B * 5, 3, 416, 320).cuda(non_blocking=True)
        mbin = mbin.reshape(B * 5, 1, 416, 320).cuda(non_blocking=True)
        ref = ref.reshape(B * 5, 15, 416, 320).cuda(non_blocking=True)
        rm = rm.reshape(B * 5, 5, 3, 256, 256).cuda(non_blocking=True)
        dsc = dsc.reshape(B * 5, 29, 5).cuda(non_blocking=True)
        dsf = dsf.cuda(non_blocking=True)
        ay_v = ay_v.reshape(B * 5).cuda(non_blocking=True)
        luma_v = luma_v.reshape(B * 5).cuda(non_blocking=True)
        lip_c = lip_c.cuda(non_blocking=True)

        frozen_anchor_out = None
        bright_frontal = None
        if preset["lambda_anchor"] > 0.0:
            bright_frontal = (ay_v <= tau0) & (luma_v >= 80.0)
            if bool(torch.any(bright_frontal)):
                with torch.no_grad():
                    bf_zeros = torch.zeros_like(ay_v[bright_frontal])
                    model.gate_ctx.g_pose = bf_zeros
                    model.gate_ctx.g_app = bf_zeros
                    model.gate_ctx.mask_bin = None
                    try:
                        frozen_anchor_out = model.backbone(msk[bright_frontal], ref[bright_frontal], rm[bright_frontal], dsc[bright_frontal]).detach()
                    finally:
                        model.gate_ctx.g_pose = None
                        model.gate_ctx.g_app = None

        set_requires_grad(net_dI, False)
        set_requires_grad(net_dV, False)
        fake_out = model(msk, ref, rm, dsc, ay_v, mask_bin=mbin, face_luma=luma_v)
        fake_det = fake_out.detach()

        _, pred_fake_dI_g = net_dI(fake_out)
        _, pred_fake_dV_g = net_dV(fake_out.reshape(B, 15, 416, 320))

        fake_half = F.avg_pool2d(fake_out, 3, 2, 1, count_include_pad=False)
        src_half = F.interpolate(src, scale_factor=0.5, mode="bilinear", align_corners=False)
        with torch.no_grad():
            perc_real = [t.detach() for t in net_vgg(src)]
            perc_real_h = [t.detach() for t in net_vgg(src_half)]
        perc_fake = net_vgg(fake_out)
        perc_fake_h = net_vgg(fake_half)
        loss_perc = sum(
            criterion_l1(perc_fake[i], perc_real[i]) + criterion_l1(perc_fake_h[i], perc_real_h[i])
            for i in range(len(perc_real))
        ) / (len(perc_real) * 2.0) * 10.0

        loss_g_dI = criterion_gan(pred_fake_dI_g, True)
        loss_g_dV = criterion_gan(pred_fake_dV_g, True)

        fake_15 = fake_out.reshape(B, 15, 416, 320)
        if preset["use_para_sync"]:
            ay_clip = ay_v.reshape(B, 5).mean(dim=1)
            fake_clip_mouth = extract_para_sync_mouth_batch(fake_15, lip_c, ay_clip, tau0, tau1)
        else:
            fake_clip_mouth = fake_15[:, :, 128:384, 32:288]
        sync_score = net_lipsync(fake_clip_mouth, dsf)
        loss_sync = criterion_mse(sync_score, real_tensor.expand_as(sync_score)) * float(preset["lambda_sync"])

        loss_lab = torch.tensor(0.0, device=src.device)
        if preset["use_roi_lab"] and preset["lambda_lab"] > 0.0:
            loss_lab = rgb_to_ycbcr_loss(fake_out, src, mbin) * float(preset["lambda_lab"])

        loss_anchor = torch.tensor(0.0, device=src.device)
        if frozen_anchor_out is not None and bright_frontal is not None:
            loss_anchor = criterion_l1(fake_out[bright_frontal], frozen_anchor_out) * float(preset["lambda_anchor"])
            del frozen_anchor_out

        loss_g = loss_perc + loss_g_dI + loss_g_dV + loss_sync + loss_lab + loss_anchor
        if not torch.isfinite(loss_g):
            raise RuntimeError(f"Non-finite loss_g at step {step_num + 1}: {loss_g}")
        (loss_g / grad_accum).backward()
        del fake_out, fake_15, fake_half, src_half, perc_real, perc_fake, perc_real_h, perc_fake_h, pred_fake_dI_g, pred_fake_dV_g, fake_clip_mouth, sync_score

        set_requires_grad(net_dI, True)
        _, pred_fake_dI = net_dI(fake_det)
        _, pred_real_dI = net_dI(src)
        loss_dI = 0.5 * (criterion_gan(pred_fake_dI, False) + criterion_gan(pred_real_dI, True))
        (loss_dI / grad_accum).backward()
        del pred_fake_dI, pred_real_dI

        set_requires_grad(net_dV, True)
        _, pred_fake_dV = net_dV(fake_det.reshape(B, 15, 416, 320))
        _, pred_real_dV = net_dV(src.reshape(B, 15, 416, 320))
        loss_dV = 0.5 * (criterion_gan(pred_fake_dV, False) + criterion_gan(pred_real_dV, True))
        (loss_dV / grad_accum).backward()
        del fake_det, pred_fake_dV, pred_real_dV

        acc["loss_g"] += float(loss_g.item()) / grad_accum
        acc["loss_perc"] += float(loss_perc.item()) / grad_accum
        acc["loss_sync"] += float(loss_sync.item()) / grad_accum
        acc["loss_lab"] += float(loss_lab.item()) / grad_accum
        acc["loss_anchor"] += float(loss_anchor.item()) / grad_accum
        acc["loss_dI"] += float(loss_dI.item()) / grad_accum
        acc["loss_dV"] += float(loss_dV.item()) / grad_accum
        accum_idx += 1
        if accum_idx < grad_accum:
            continue

        step_num += 1
        accum_idx = 0
        mult_g = compute_lr_mult(step_num, steps, const_steps=const_steps, min_ratio=0.1)
        mult_d = compute_lr_mult(step_num, steps, const_steps=const_steps, min_ratio=float(preset["min_lr_d"]))
        for pg in opt_g.param_groups:
            pg["lr"] = lr_g * mult_g
        for pg in opt_dI.param_groups:
            pg["lr"] = lr_d * mult_d
        for pg in opt_dV.param_groups:
            pg["lr"] = lr_d * mult_d

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt_g.step()
        opt_g.zero_grad(set_to_none=True)
        if ema is not None:
            ema.update(model, step=step_num)

        torch.nn.utils.clip_grad_norm_(net_dI.parameters(), 1.0)
        opt_dI.step()
        opt_dI.zero_grad(set_to_none=True)

        torch.nn.utils.clip_grad_norm_(net_dV.parameters(), 1.0)
        opt_dV.step()
        opt_dV.zero_grad(set_to_none=True)

        vals = {k: round(v, 5) for k, v in acc.items()}
        vals["step"] = step_num
        acc = {k: 0.0 for k in acc}
        history.append(vals)

        if step_num % log_every == 0 or step_num == 1 or step_num == steps:
            alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
            print(
                f"[{now_iso()}] [{arm_name}] step {step_num}/{steps} g={vals['loss_g']:.4f} "
                f"perc={vals['loss_perc']:.4f} sync={vals['loss_sync']:.4f} lab={vals['loss_lab']:.4f} "
                f"anc={vals['loss_anchor']:.4f} vram={alloc_mb:.0f}/{res_mb:.0f}MiB",
                flush=True,
            )

        if step_num in (300, 600, 900, steps):
            payload = {
                "step": step_num,
                "arm": arm_name,
                "seed": seed,
                "use_para": use_para,
                "use_cpam": use_cpam,
                "model_config": model.config_dict(),
                "adapter": model.adapter_state_dict(),
                "adapter_ema": ema.state_dict() if ema is not None else None,
            }
            torch.save(payload, ckpt_dir / f"step_{step_num:04d}.pth")

        if step_num >= steps:
            break

    # Strict invariants: frozen backbone + 48 SyncBN buffers + audio_encoder untouched
    cur_bb_sd = model.frozen_backbone_state_dict()
    bb_max_diff = max(float((cur_bb_sd[k].float() - init_bb_sd[k].float()).abs().max().item()) for k in init_bb_sd)
    bn_max_diff = max(
        float((cur_bb_sd[k].float() - init_bb_sd[k].float()).abs().max().item())
        for k in init_bb_sd if "running_mean" in k or "running_var" in k
    )
    assert bb_max_diff == 0.0, f"Frozen backbone mutated: {bb_max_diff}"
    assert bn_max_diff == 0.0, f"Frozen SyncBN mutated: {bn_max_diff}"

    summary = {
        "arm": arm_name,
        "seed": seed,
        "steps": steps,
        "tau0": tau0,
        "tau1": tau1,
        "use_para": use_para,
        "use_cpam": use_cpam,
        "model_config": model.config_dict(),
        "preset": preset,
        "pose_wrapped_layers": n_pose_l,
        "app_wrapped_layers": n_app_l,
        "trainable_params": trainable_count,
        "trainable_pct": round(100.0 * trainable_count / model.backbone_params_count, 3),
        "frozen_backbone_max_diff": bb_max_diff,
        "max_bn_running_diff": bn_max_diff,
        "elapsed_seconds": round(time.time() - t0, 2),
        "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2),
        "final_ckpt": str(final_ckpt),
        "last_step": history[-1] if history else None,
    }
    (ckpt_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    del model, net_dI, net_dV, net_vgg, net_lipsync, opt_g, opt_dI, opt_dV, init_bb_sd, cur_bb_sd
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, default=Path("manifests/train_clean_v2_final_manifest.json"))
    parser.add_argument("--models-ckpt", type=Path, default=Path("weights/IPTalker_checkpoint.models_only.pth"))
    parser.add_argument("--syncnet-ckpt", type=Path, default=Path("weights/syncnet_256mouth.pth"))
    parser.add_argument("--exp-dir", type=Path, default=Path("runs/EXP-20261213-03"))
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--const-steps", type=int, default=600)
    parser.add_argument("--tau0", type=float, default=12.0)
    parser.add_argument("--tau1", type=float, default=40.0)
    parser.add_argument("--no-para", action="store_true")
    parser.add_argument("--no-cpam", action="store_true")
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--arm-suffix", type=str, default="")
    args = parser.parse_args()

    man = json.loads(args.train_manifest.read_text(encoding="utf-8"))
    entries = man["train_clean"]
    print(f"[{now_iso()}] Loaded {len(entries)} clean active-speech train clips from {args.train_manifest}", flush=True)

    for arm in args.arms:
        if arm not in ARM_PRESETS:
            raise ValueError(f"Unknown arm: {arm}. Choices: {sorted(ARM_PRESETS)}")
        run_name = f"{arm}{args.arm_suffix}"
        ckpt_dir = args.exp_dir / "checkpoints" / run_name
        train_arm(
            arm_name=run_name,
            preset=ARM_PRESETS[arm],
            entries=entries,
            models_ckpt=args.models_ckpt,
            syncnet_ckpt=args.syncnet_ckpt,
            ckpt_dir=ckpt_dir,
            steps=args.steps,
            const_steps=args.const_steps,
            tau0=args.tau0,
            tau1=args.tau1,
            use_para=not args.no_para,
            use_cpam=not args.no_cpam,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
