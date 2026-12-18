#!/usr/bin/env python3
"""PA-LoRA-IPTalker: Full 880-clip Training, Full Val Eval & Frontend/Gate Ablations (EXP-20261126-01)."""

import os
import argparse
import gc
import json
import math
import random
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import mediapipe as mp_lib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.spatial import ConvexHull
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

UPSTREAM_DIR = Path(os.environ.get("IPTALKER_DIR", "third_party/IPTalker"))
if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from model.Discriminator import Discriminator  # noqa: E402
from model.IPTalker import IPTalker  # noqa: E402
from model.Syncnet import SyncNetPerception  # noqa: E402
from utils.training_utils import GANLoss  # noqa: E402


class PureVgg19(nn.Module):
    """Pure-PyTorch VGG19 perceptual extractor matching upstream model.VGG19 without torchvision."""

    def __init__(self, requires_grad: bool = False):
        super().__init__()
        cfg = [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512]
        layers = []
        in_c = 3
        for v in cfg:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.append(nn.Conv2d(in_c, v, kernel_size=3, padding=1))
                layers.append(nn.ReLU(inplace=True))
                in_c = v
        features = nn.Sequential(*layers)
        sd = torch.hub.load_state_dict_from_url(
            "https://download.pytorch.org/models/vgg19-dcbb9e9d.pth",
            map_location="cpu",
            progress=False,
        )
        feat_sd = {k.replace("features.", "", 1): v for k, v in sd.items() if k.startswith("features.")}
        sub_sd = {k: feat_sd[k] for k in features.state_dict().keys()}
        features.load_state_dict(sub_sd, strict=True)

        self.slice1 = nn.Sequential(*[features[x] for x in range(2)])
        self.slice2 = nn.Sequential(*[features[x] for x in range(2, 7)])
        self.slice3 = nn.Sequential(*[features[x] for x in range(7, 12)])
        self.slice4 = nn.Sequential(*[features[x] for x in range(12, 21)])
        self.slice5 = nn.Sequential(*[features[x] for x in range(21, 30)])

        self.mean = nn.Parameter(torch.Tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1), requires_grad=False)
        self.std = nn.Parameter(torch.Tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1), requires_grad=False)
        if not requires_grad:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, x):
        x = (x - self.mean) / self.std
        h1 = self.slice1(x)
        h2 = self.slice2(h1)
        h3 = self.slice3(h2)
        h4 = self.slice4(h3)
        h5 = self.slice5(h4)
        return [h1, h2, h3, h4, h5]


TZ_SH = timezone(timedelta(hours=8))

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

DILATE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
ERODE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

INNER_TOP_IDX = 13
INNER_BOTTOM_IDX = 14
LEFT_CORNER_IDX = 61
RIGHT_CORNER_IDX = 291
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

TAU0 = 12.0
TAU1 = 40.0

TOP_LEVEL_GROUPS = (
    "source_in_conv",
    "ref_in_conv",
    "ref_mouth_in_conv",
    "fusion_conv",
    "audio_encoder",
    "token_fusion",
    "appearance_conv_list",
    "adain_net",
    "spade_decoder",
    "transformer_encoder",
)


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def strip_module_prefix(state_dict: dict) -> dict:
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state_dict.items()}


def smoothstep_np(abs_yaw: float, tau0: float = TAU0, tau1: float = TAU1) -> float:
    u = max(0.0, min(1.0, (float(abs_yaw) - tau0) / (tau1 - tau0)))
    return u * u * (3.0 - 2.0 * u)


def smoothstep_torch(abs_yaw: torch.Tensor, tau0: float = TAU0, tau1: float = TAU1) -> torch.Tensor:
    u = torch.clamp((abs_yaw - tau0) / (tau1 - tau0), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def hull_mask_binary(shape_hw: tuple, pts: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape_hw, dtype=np.uint8)
    if len(pts) < 3:
        return mask
    hull = ConvexHull(pts)
    poly = np.round(pts[hull.vertices]).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1)
    return mask


def compute_compact_asym_mask(lms_320x416: np.ndarray, shift_px: int = 6) -> np.ndarray:
    face_mask = hull_mask_binary((416, 320), lms_320x416)
    face_eroded = cv2.erode(face_mask, ERODE_K)

    x_nose = float(lms_320x416[1, 0])
    d_left = x_nose - float(np.min(lms_320x416[:, 0]))
    d_right = float(np.max(lms_320x416[:, 0])) - x_nose
    shifted = np.zeros_like(face_mask)
    if d_left < d_right:
        shifted[:, shift_px:] = face_mask[:, :-shift_px]
    else:
        shifted[:, :-shift_px] = face_mask[:, shift_px:]

    face_safe = (face_eroded & shifted).astype(np.uint8)
    comp_dil = cv2.dilate(hull_mask_binary((416, 320), lms_320x416[COMPACT_MOUTH_INDEX]), DILATE_K)
    return (comp_dil & face_safe).astype(np.uint8)


def compute_cpam_mask_binary(lms_320x416: np.ndarray, abs_yaw: float) -> np.ndarray:
    """CPAM: SDF morph between M_orig and M_compact_asym controlled by smoothstep(|yaw|)."""
    w = smoothstep_np(abs_yaw)
    m_orig = hull_mask_binary((416, 320), lms_320x416[ALL_MOUTH_INDEX])
    if w <= 1e-6:
        return m_orig
    m_asym = compute_compact_asym_mask(lms_320x416)
    if w >= 1.0 - 1e-6:
        return m_asym
    sdf_orig = cv2.distanceTransform(m_orig, cv2.DIST_L2, 3) - cv2.distanceTransform((1 - m_orig).astype(np.uint8), cv2.DIST_L2, 3)
    sdf_asym = cv2.distanceTransform(m_asym, cv2.DIST_L2, 3) - cv2.distanceTransform((1 - m_asym).astype(np.uint8), cv2.DIST_L2, 3)
    sdf_blend = (1.0 - w) * sdf_orig + w * sdf_asym
    return (sdf_blend > 0.0).astype(np.uint8)


def extract_ref_mouth_para(ref_img_rgb01: np.ndarray, lms_320x416: np.ndarray, abs_yaw: float) -> np.ndarray:
    """PARA: Pose-adaptive smooth interpolation of 256x256 reference mouth center."""
    w = smoothstep_np(abs_yaw)
    if w <= 1e-6:
        return ref_img_rgb01[128:384, 32:288, :]
    mouth_pts = lms_320x416[MOUTH_LIP_INDEX]
    mx = float(np.mean(mouth_pts[:, 0]))
    my = float(np.mean(mouth_pts[:, 1]))
    cx = int(round((1.0 - w) * 160.0 + w * mx))
    cy = int(round((1.0 - w) * 256.0 + w * my))
    pad = 256
    padded = cv2.copyMakeBorder(ref_img_rgb01, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    x0 = cx + pad - 128
    y0 = cy + pad - 128
    return padded[y0:y0 + 256, x0:x0 + 256, :]


def extract_ref_mouth_by_mode(ref_img_rgb01: np.ndarray, lms_320x416: np.ndarray, abs_yaw: float, frontend_mode: str) -> np.ndarray:
    if frontend_mode == "pa":
        return extract_ref_mouth_para(ref_img_rgb01, lms_320x416, abs_yaw)
    if frontend_mode == "original":
        return ref_img_rgb01[128:384, 32:288, :]
    raise ValueError(f"Unknown frontend_mode: {frontend_mode}")


def compute_mask_by_mode(lms_320x416: np.ndarray, abs_yaw: float, frontend_mode: str) -> np.ndarray:
    if frontend_mode == "pa":
        return compute_cpam_mask_binary(lms_320x416, abs_yaw)
    if frontend_mode == "original":
        return hull_mask_binary((416, 320), lms_320x416[ALL_MOUTH_INDEX])
    raise ValueError(f"Unknown frontend_mode: {frontend_mode}")


def load_clip_entries(manifest_path: Path, split_key: str) -> list:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = []
    for item in man[split_key]:
        cdir = Path(item["clip_dir"])
        meta_p = cdir / "meta.npz"
        ds_p = Path(item["ds_npy_path"]) if "ds_npy_path" in item else (cdir / "ds.npy")
        if not meta_p.exists() or not ds_p.exists():
            continue
        meta = np.load(meta_p)
        ds = np.load(ds_p)
        usable_t = min(int(meta["lms_crop"].shape[0]), int(ds.shape[0]), int(meta["yaws"].shape[0]))
        if usable_t < 12:
            continue
        ent = dict(item)
        ent["usable_t"] = usable_t
        entries.append(ent)
    return entries


def pick_five_refs(usable_t: int, exclude_range: tuple, rng: random.Random) -> list:
    ex_s, ex_e = exclude_range
    candidates = [i for i in range(usable_t) if not (ex_s <= i < ex_e)]
    if len(candidates) < 5:
        candidates = list(range(usable_t))
    pool = list(candidates)
    rng.shuffle(pool)
    picked = []
    for idx in pool:
        if all(abs(idx - p) >= 10 for p in picked):
            picked.append(idx)
            if len(picked) == 5:
                return picked
    for idx in pool:
        if idx not in picked:
            picked.append(idx)
            if len(picked) == 5:
                return picked
    while len(picked) < 5:
        picked.append(rng.choice(candidates))
    return picked


class PATrainDataset(Dataset):
    def __init__(self, entries: list, frontend_mode: str = "pa", seed: int = 456):
        self.entries = entries
        self.frontend_mode = frontend_mode
        self.rng = random.Random(seed)
        self.cache = {}
        for idx, ent in enumerate(entries):
            cdir = Path(ent["clip_dir"])
            meta = np.load(cdir / "meta.npz")
            ds = np.load(cdir / "ds.npy")
            self.cache[idx] = {
                "cdir": cdir,
                "lms_crop": meta["lms_crop"],
                "yaws": meta["yaws"],
                "ds": ds,
                "usable_t": ent["usable_t"],
            }

    def __len__(self):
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
        ref_indices = pick_five_refs(usable_t, (start + 2, start + 7), self.rng)

        ref_imgs = []
        ref_mouths = []
        for r_idx in ref_indices:
            bgr = cv2.imread(str(cdir / "face_crops" / f"{r_idx:06d}.jpg"))
            rgb01 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rm = extract_ref_mouth_by_mode(rgb01, lms_crop[r_idx], abs(float(yaws[r_idx])), self.frontend_mode)
            ref_imgs.append(rgb01)
            ref_mouths.append(rm)
        ref_cat = np.concatenate(ref_imgs, axis=2)  # (416, 320, 15)
        ref_mouth_stack = np.stack(ref_mouths, axis=0)  # (5, 256, 256, 3)

        source_clip_list = []
        source_mask_list = []
        ds_clip_list = []
        abs_yaw_list = []
        for t in range(start + 2, start + 7):
            bgr = cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg"))
            rgb01 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ay = abs(float(yaws[t]))
            m_bin = compute_mask_by_mode(lms_crop[t], ay, self.frontend_mode)
            masked = rgb01.copy()
            masked[m_bin > 0] = 0.0
            source_clip_list.append(rgb01)
            source_mask_list.append(masked)
            ds_clip_list.append(ds[t - 2:t + 3])
            abs_yaw_list.append(ay)

        source_clip = np.stack(source_clip_list, axis=0)
        source_mask = np.stack(source_mask_list, axis=0)
        ds_clip = np.stack(ds_clip_list, axis=0)
        ds_full = ds[start:start + 9]
        ay_arr = np.array(abs_yaw_list, dtype=np.float32)

        ref_clip = np.broadcast_to(ref_cat[None, ...], (5, 416, 320, 15)).copy()
        ref_mouth_clip = np.broadcast_to(ref_mouth_stack[None, ...], (5, 5, 256, 256, 3)).copy()

        t_src = torch.from_numpy(source_clip).float().permute(0, 3, 1, 2)
        t_msk = torch.from_numpy(source_mask).float().permute(0, 3, 1, 2)
        t_ref = torch.from_numpy(ref_clip).float().permute(0, 3, 1, 2)
        t_rm = torch.from_numpy(ref_mouth_clip).float().permute(0, 1, 4, 2, 3)
        t_dsc = torch.from_numpy(ds_clip).float().permute(0, 2, 1)
        t_dsf = torch.from_numpy(ds_full).float().permute(1, 0)
        t_ay = torch.from_numpy(ay_arr).float()

        if do_flip:
            t_src = torch.flip(t_src, [3])
            t_msk = torch.flip(t_msk, [3])
            t_ref = torch.flip(t_ref, [3])
            t_rm = torch.flip(t_rm, [4])

        return t_src, t_msk, t_ref, t_rm, t_dsc, t_dsf, t_ay


def build_pose_sampler(entries: list, total_samples: int, seed: int) -> WeightedRandomSampler:
    bucket_targets = {"gt_45": 0.45, "30_45": 0.40, "15_30": 0.15, "le_15": 0.0}
    counts = {}
    for e in entries:
        b = e["angle_bucket_p90"]
        counts[b] = counts.get(b, 0) + 1
    weights = []
    for e in entries:
        b = e["angle_bucket_p90"]
        t_w = bucket_targets.get(b, 0.0)
        w = (t_w / max(1, counts.get(b, 1))) if t_w > 0.0 else 0.0
        weights.append(w)
    gen = torch.Generator()
    gen.manual_seed(seed)
    return WeightedRandomSampler(weights=weights, num_samples=total_samples, replacement=True, generator=gen)


class PoseGateContext:
    """Holds per-forward pose gate vector g of shape (N,) in [0, 1]."""

    def __init__(self):
        self.g = None


class _PoseGatedLoRABase(nn.Module):
    """Base mixin for pose-gated LoRA wrappers preserving frozen base module and hooks."""

    def __init__(self, base: nn.Module, gate_ctx: PoseGateContext, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.gate_ctx = gate_ctx
        self.scale = float(alpha) / float(rank)

    def _apply_gate(self, batch_dim: int, delta: torch.Tensor) -> torch.Tensor:
        g = self.gate_ctx.g
        if g is None:
            raise RuntimeError("PoseGateContext.g must be set before calling backbone forward")
        if batch_dim == g.shape[0]:
            g_use = g
        elif batch_dim == g.shape[0] * 5:
            g_use = g.repeat_interleave(5, dim=0)
        else:
            raise RuntimeError(f"Batch mismatch in LoRA gate: input N={batch_dim}, gate N={g.shape[0]}")
        view_shape = (g_use.shape[0],) + (1,) * (delta.ndim - 1)
        return g_use.view(view_shape) * (self.scale * delta)


class PoseGatedLoRAConv2d(_PoseGatedLoRABase):
    def __init__(self, base: nn.Conv2d, gate_ctx: PoseGateContext, rank: int, alpha: float):
        super().__init__(base, gate_ctx, rank, alpha)
        assert base.groups == 1, f"Unsupported Conv2d groups={base.groups}"
        r_eff = min(rank, base.in_channels, base.out_channels)
        self.lora_A = nn.Conv2d(
            base.in_channels,
            r_eff,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
        )
        self.lora_B = nn.Conv2d(r_eff, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(x.shape[0], delta)


class PoseGatedLoRAConvTranspose2d(_PoseGatedLoRABase):
    def __init__(self, base: nn.ConvTranspose2d, gate_ctx: PoseGateContext, rank: int, alpha: float):
        super().__init__(base, gate_ctx, rank, alpha)
        assert base.groups == 1, f"Unsupported ConvTranspose2d groups={base.groups}"
        r_eff = min(rank, base.in_channels, base.out_channels)
        self.lora_A = nn.Conv2d(base.in_channels, r_eff, kernel_size=1, bias=False)
        self.lora_B = nn.ConvTranspose2d(
            r_eff,
            base.out_channels,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            output_padding=base.output_padding,
            dilation=base.dilation,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(x.shape[0], delta)


class PoseGatedLoRAConv1d(_PoseGatedLoRABase):
    def __init__(self, base: nn.Conv1d, gate_ctx: PoseGateContext, rank: int, alpha: float):
        super().__init__(base, gate_ctx, rank, alpha)
        assert base.groups == 1, f"Unsupported Conv1d groups={base.groups}"
        r_eff = min(rank, base.in_channels, base.out_channels)
        self.lora_A = nn.Conv1d(
            base.in_channels,
            r_eff,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
        )
        self.lora_B = nn.Conv1d(r_eff, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(x.shape[0], delta)


class PoseGatedLoRALinear(_PoseGatedLoRABase):
    def __init__(self, base: nn.Linear, gate_ctx: PoseGateContext, rank: int, alpha: float):
        super().__init__(base, gate_ctx, rank, alpha)
        r_eff = min(rank, base.in_features, base.out_features)
        self.lora_A = nn.Linear(base.in_features, r_eff, bias=False)
        self.lora_B = nn.Linear(r_eff, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(x.shape[0], delta)


def inject_pose_gated_lora(module: nn.Module, gate_ctx: PoseGateContext, rank: int, alpha: float, prefix: str = "") -> list:
    """Recursively wrap Conv2d/ConvTranspose2d/Conv1d/Linear except MultiheadAttention.out_proj."""
    wrapped = []
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if full_name.endswith("self_attn.out_proj"):
            continue
        if isinstance(child, nn.Conv2d):
            setattr(module, child_name, PoseGatedLoRAConv2d(child, gate_ctx, rank, alpha))
            wrapped.append(full_name)
        elif isinstance(child, nn.ConvTranspose2d):
            setattr(module, child_name, PoseGatedLoRAConvTranspose2d(child, gate_ctx, rank, alpha))
            wrapped.append(full_name)
        elif isinstance(child, nn.Conv1d):
            setattr(module, child_name, PoseGatedLoRAConv1d(child, gate_ctx, rank, alpha))
            wrapped.append(full_name)
        elif isinstance(child, nn.Linear):
            setattr(module, child_name, PoseGatedLoRALinear(child, gate_ctx, rank, alpha))
            wrapped.append(full_name)
        else:
            wrapped.extend(inject_pose_gated_lora(child, gate_ctx, rank, alpha, full_name))
    return wrapped


class PALoRAIPTalker(nn.Module):
    """IPTalker with frozen backbone + BN/spectral_norm eval lock + internal LoRA."""

    def __init__(self, backbone: IPTalker, rank: int, alpha: float, gate_mode: str = "smoothstep"):
        super().__init__()
        assert gate_mode in ("smoothstep", "always_one"), f"Unsupported gate_mode: {gate_mode}"
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone_params_count = sum(p.numel() for p in self.backbone.parameters())

        self.gate_ctx = PoseGateContext()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.gate_mode = gate_mode
        self.wrapped_layers = inject_pose_gated_lora(self.backbone, self.gate_ctx, self.rank, self.alpha)
        if hasattr(self.backbone, "transformer_encoder"):
            if hasattr(self.backbone.transformer_encoder, "enable_nested_tensor"):
                self.backbone.transformer_encoder.enable_nested_tensor = False
            for layer in self.backbone.transformer_encoder.layers:
                layer.activation_relu_or_gelu = 0
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def lora_state_dict(self) -> dict:
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if ".lora_A." in k or ".lora_B." in k
        }

    def frozen_backbone_state_dict(self) -> dict:
        return {
            k: v.detach().cpu()
            for k, v in self.backbone.state_dict().items()
            if ".lora_A." not in k and ".lora_B." not in k
        }

    def load_lora_state_dict(self, sd: dict) -> None:
        cur_keys = set(self.lora_state_dict().keys())
        in_keys = set(sd.keys())
        if cur_keys != in_keys:
            missing = cur_keys - in_keys
            unexpected = in_keys - cur_keys
            raise KeyError(f"LoRA state_dict mismatch: missing={len(missing)}, unexpected={len(unexpected)}")
        self.load_state_dict(sd, strict=False)

    def forward(
        self,
        source_img: torch.Tensor,
        ref_img: torch.Tensor,
        ref_mouth: torch.Tensor,
        audio_feature: torch.Tensor,
        abs_yaw: torch.Tensor,
    ) -> torch.Tensor:
        if self.gate_mode == "smoothstep":
            self.gate_ctx.g = smoothstep_torch(abs_yaw).view(-1)
        else:
            self.gate_ctx.g = torch.ones_like(abs_yaw, dtype=torch.float32).view(-1)
        try:
            return self.backbone(source_img, ref_img, ref_mouth, audio_feature)
        finally:
            self.gate_ctx.g = None


def load_net_g_sd(ckpt_path: Path) -> dict:
    raw = torch.load(ckpt_path, map_location="cpu")
    if "state_dict" in raw and "net_g" in raw["state_dict"]:
        return strip_module_prefix(raw["state_dict"]["net_g"])
    if "net_g" in raw:
        return strip_module_prefix(raw["net_g"])
    return strip_module_prefix(raw)


def build_pa_lora_model(models_ckpt_or_netg: Path, rank: int, alpha: float, gate_mode: str = "smoothstep") -> PALoRAIPTalker:
    backbone = IPTalker(3, 15, 29)
    backbone.load_state_dict(load_net_g_sd(models_ckpt_or_netg), strict=True)
    return PALoRAIPTalker(backbone, rank=rank, alpha=alpha, gate_mode=gate_mode).cuda()


def init_training_models(models_ckpt: Path, syncnet_ckpt: Path, rank: int, alpha: float, gate_mode: str = "smoothstep"):
    ckpt = torch.load(models_ckpt, map_location="cpu")
    sd = ckpt["state_dict"]
    backbone = IPTalker(3, 15, 29)
    backbone.load_state_dict(strip_module_prefix(sd["net_g"]), strict=True)
    model = PALoRAIPTalker(backbone, rank=rank, alpha=alpha, gate_mode=gate_mode).cuda()

    net_dI = Discriminator(3, 64, 4, 256).cuda()
    net_dV = Discriminator(15, 64, 4, 256).cuda()
    net_dI.load_state_dict(strip_module_prefix(sd["net_dI"]), strict=True)
    net_dV.load_state_dict(strip_module_prefix(sd["net_dV"]), strict=True)

    net_vgg = PureVgg19().cuda().eval()
    net_lipsync = SyncNetPerception(str(syncnet_ckpt)).cuda().eval()
    return model, net_dI, net_dV, net_vgg, net_lipsync


def set_requires_grad(model: nn.Module, flag: bool) -> None:
    for param in model.parameters():
        param.requires_grad_(flag)


def compute_lr_mult(step_1based: int, total_steps: int, const_steps: int = 600, min_ratio: float = 0.1) -> float:
    if step_1based <= const_steps or total_steps <= const_steps:
        return 1.0
    progress = min(1.0, float(step_1based - const_steps) / float(total_steps - const_steps))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def _prepare_identity_batch(val_entries: list, yaw_deg: float, frontend_mode: str):
    ent = val_entries[0]
    cdir = Path(ent["clip_dir"])
    meta = np.load(cdir / "meta.npz")
    lms_crop = meta["lms_crop"]
    ds = np.load(cdir / "ds.npy")
    rng = random.Random(456)
    r_idxs = pick_five_refs(ent["usable_t"], (-1, -1), rng)
    r_imgs, r_ms = [], []
    for ri in r_idxs:
        rgb01 = cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{ri:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        r_imgs.append(rgb01)
        r_ms.append(extract_ref_mouth_by_mode(rgb01, lms_crop[ri], yaw_deg, frontend_mode))
    ref_t = torch.from_numpy(np.concatenate(r_imgs, axis=2)).permute(2, 0, 1).unsqueeze(0).expand(5, -1, -1, -1).float().cuda()
    rm_t = torch.from_numpy(np.stack(r_ms, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).expand(5, -1, -1, -1, -1).float().cuda()
    ds_pad = np.pad(ds[:ent["usable_t"]], ((2, 2), (0, 0)), mode="edge")
    msks, dscs = [], []
    for t in range(5):
        rgb01 = cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        m_bin = compute_mask_by_mode(lms_crop[t], yaw_deg, frontend_mode)
        mk = rgb01.copy()
        mk[m_bin > 0] = 0.0
        msks.append(mk)
        dscs.append(ds_pad[t:t + 5])
    msk_t = torch.from_numpy(np.stack(msks, 0)).permute(0, 3, 1, 2).float().cuda()
    dsc_t = torch.from_numpy(np.stack(dscs, 0)).permute(0, 2, 1).float().cuda()
    ay_t = torch.full((5,), float(yaw_deg), dtype=torch.float32, device=msk_t.device)
    return msk_t, ref_t, rm_t, dsc_t, ay_t


@torch.no_grad()
def verify_identity_against_backbone(
    net_g_frozen: Path,
    val_entries: list,
    rank: int,
    alpha: float,
    frontend_mode: str = "pa",
    gate_mode: str = "smoothstep",
    lora_ckpt: Path = None,
    enforce_frontal_zero: bool = True,
) -> dict:
    bb_ref = IPTalker(3, 15, 29).cuda()
    bb_ref.load_state_dict(load_net_g_sd(net_g_frozen), strict=True)
    bb_ref.eval()

    pa = build_pa_lora_model(net_g_frozen, rank=rank, alpha=alpha, gate_mode=gate_mode)
    if lora_ckpt is not None:
        ckpt = torch.load(lora_ckpt, map_location="cpu")
        pa.load_lora_state_dict(ckpt["lora"])
    pa.eval()

    msk_5, ref_5, rm_5, dsc_5, ay_5 = _prepare_identity_batch(val_entries, 5.0, frontend_mode)
    diff_5 = float(torch.max(torch.abs(pa(msk_5, ref_5, rm_5, dsc_5, ay_5) - bb_ref(msk_5, ref_5, rm_5, dsc_5))).item())

    msk_50, ref_50, rm_50, dsc_50, ay_50 = _prepare_identity_batch(val_entries, 50.0, frontend_mode)
    diff_50 = float(torch.max(torch.abs(pa(msk_50, ref_50, rm_50, dsc_50, ay_50) - bb_ref(msk_50, ref_50, rm_50, dsc_50))).item())

    wrapped_layers = len(pa.wrapped_layers)
    del bb_ref, pa, msk_5, ref_5, rm_5, dsc_5, ay_5, msk_50, ref_50, rm_50, dsc_50, ay_50
    gc.collect()
    torch.cuda.empty_cache()

    assert wrapped_layers == 168, f"Expected 168 wrapped layers, got {wrapped_layers}"
    if enforce_frontal_zero and gate_mode == "smoothstep":
        assert diff_5 < 1e-5, f"Frontal identity mismatch (yaw=5): {diff_5}"
    if lora_ckpt is None:
        assert diff_50 < 1e-5, f"Pre-train zero-init mismatch (yaw=50): {diff_50}"
    else:
        assert diff_50 > 0.0, f"Post-train side output unchanged (yaw=50): {diff_50}"
    return {
        "wrapped_layers": wrapped_layers,
        "frontend_mode": frontend_mode,
        "gate_mode": gate_mode,
        "frontal_yaw5_max_diff": diff_5,
        "side_yaw50_max_diff": diff_50,
    }


def train_pa_lora_arm(
    arm_name: str,
    rank: int,
    alpha: float,
    frontend_mode: str,
    gate_mode: str,
    steps: int,
    batch_size: int,
    grad_accum: int,
    lr_g: float,
    lr_d: float,
    seed: int,
    entries: list,
    models_ckpt: Path,
    syncnet_ckpt: Path,
    ckpt_dir: Path,
    const_steps: int = 600,
    min_lr_ratio: float = 0.1,
    log_every: int = 20,
) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dataset = PATrainDataset(entries, frontend_mode=frontend_mode, seed=seed)
    sampler = build_pose_sampler(entries, total_samples=steps * batch_size * grad_accum, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)

    model, net_dI, net_dV, net_vgg, net_lipsync = init_training_models(
        models_ckpt, syncnet_ckpt, rank=rank, alpha=alpha, gate_mode=gate_mode
    )
    assert len(model.wrapped_layers) == 168, f"Expected 168 wrapped layers, got {len(model.wrapped_layers)}"

    init_backbone_sd = {k: v.clone() for k, v in model.frozen_backbone_state_dict().items()}
    init_lora_sd = {k: v.clone() for k, v in model.lora_state_dict().items()}

    total_bb_params = model.backbone_params_count
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)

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
    print(
        f"[{now_iso()}] [{arm_name}] frontend={frontend_mode} gate={gate_mode} rank={rank} alpha={alpha} "
        f"wrapped={len(model.wrapped_layers)} trainable={trainable_count:,} / backbone={total_bb_params:,} "
        f"({100.0 * trainable_count / total_bb_params:.3f}%) steps={steps} const_steps={const_steps}",
        flush=True,
    )

    history = []
    step_num = 0
    accum_idx = 0
    acc = {"loss_g": 0.0, "loss_perc": 0.0, "loss_sync": 0.0, "loss_dI": 0.0, "loss_dV": 0.0}

    opt_g.zero_grad(set_to_none=True)
    opt_dI.zero_grad(set_to_none=True)
    opt_dV.zero_grad(set_to_none=True)

    for data in loader:
        src, msk, ref, rm, dsc, dsf, ay_v = data
        B = src.shape[0]
        src = src.reshape(B * 5, 3, 416, 320).cuda(non_blocking=True)
        msk = msk.reshape(B * 5, 3, 416, 320).cuda(non_blocking=True)
        ref = ref.reshape(B * 5, 15, 416, 320).cuda(non_blocking=True)
        rm = rm.reshape(B * 5, 5, 3, 256, 256).cuda(non_blocking=True)
        dsc = dsc.reshape(B * 5, 29, 5).cuda(non_blocking=True)
        dsf = dsf.cuda(non_blocking=True)
        ay_v = ay_v.reshape(B * 5).cuda(non_blocking=True)

        set_requires_grad(net_dI, False)
        set_requires_grad(net_dV, False)
        fake_out = model(msk, ref, rm, dsc, ay_v)
        fake_det = fake_out.detach()

        _, pred_fake_dI_g = net_dI(fake_out)
        _, pred_fake_dV_g = net_dV(fake_out.reshape(B, 15, 416, 320))

        fake_half = F.avg_pool2d(fake_out, 3, 2, 1, count_include_pad=False)
        src_half = F.interpolate(src, scale_factor=0.5, mode="bilinear", align_corners=False)
        perc_real = net_vgg(src)
        perc_fake = net_vgg(fake_out)
        perc_real_h = net_vgg(src_half)
        perc_fake_h = net_vgg(fake_half)
        loss_perc = 0.0
        for i in range(len(perc_real)):
            loss_perc = loss_perc + criterion_l1(perc_fake[i], perc_real[i]) + criterion_l1(perc_fake_h[i], perc_real_h[i])
        loss_perc = (loss_perc / (len(perc_real) * 2)) * 10.0

        loss_g_dI = criterion_gan(pred_fake_dI_g, True)
        loss_g_dV = criterion_gan(pred_fake_dV_g, True)

        fake_clip_mouth = fake_out.reshape(B, 15, 416, 320)[:, :, 128:384, 32:288]
        sync_score = net_lipsync(fake_clip_mouth, dsf)
        loss_sync = criterion_mse(sync_score, real_tensor.expand_as(sync_score)) * 0.1

        loss_g = loss_perc + loss_g_dI + loss_g_dV + loss_sync
        if not torch.isfinite(loss_g):
            raise RuntimeError(f"Non-finite loss_g at opt_step {step_num + 1}: g={loss_g}")
        (loss_g / grad_accum).backward()
        del fake_out, fake_half, src_half, perc_real, perc_fake, perc_real_h, perc_fake_h, pred_fake_dI_g, pred_fake_dV_g, fake_clip_mouth, sync_score

        set_requires_grad(net_dI, True)
        _, pred_fake_dI = net_dI(fake_det)
        _, pred_real_dI = net_dI(src)
        loss_dI = 0.5 * (criterion_gan(pred_fake_dI, False) + criterion_gan(pred_real_dI, True))
        if not torch.isfinite(loss_dI):
            raise RuntimeError(f"Non-finite loss_dI at opt_step {step_num + 1}: dI={loss_dI}")
        (loss_dI / grad_accum).backward()
        del pred_fake_dI, pred_real_dI

        set_requires_grad(net_dV, True)
        cond_fake_dV = fake_det.reshape(B, 15, 416, 320)
        cond_real_dV = src.reshape(B, 15, 416, 320)
        _, pred_fake_dV = net_dV(cond_fake_dV)
        _, pred_real_dV = net_dV(cond_real_dV)
        loss_dV = 0.5 * (criterion_gan(pred_fake_dV, False) + criterion_gan(pred_real_dV, True))
        if not torch.isfinite(loss_dV):
            raise RuntimeError(f"Non-finite loss_dV at opt_step {step_num + 1}: dV={loss_dV}")
        (loss_dV / grad_accum).backward()
        del fake_det, cond_fake_dV, cond_real_dV, pred_fake_dV, pred_real_dV

        acc["loss_g"] += float(loss_g.item()) / grad_accum
        acc["loss_perc"] += float(loss_perc.item()) / grad_accum
        acc["loss_sync"] += float(loss_sync.item()) / grad_accum
        acc["loss_dI"] += float(loss_dI.item()) / grad_accum
        acc["loss_dV"] += float(loss_dV.item()) / grad_accum
        accum_idx += 1

        if accum_idx < grad_accum:
            continue

        step_num += 1
        accum_idx = 0

        mult = compute_lr_mult(step_num, steps, const_steps=const_steps, min_ratio=min_lr_ratio)
        cur_lr_g = lr_g * mult
        cur_lr_d = lr_d * mult
        for pg in opt_g.param_groups:
            pg["lr"] = cur_lr_g
        for pg in opt_dI.param_groups:
            pg["lr"] = cur_lr_d
        for pg in opt_dV.param_groups:
            pg["lr"] = cur_lr_d

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt_g.step()
        opt_g.zero_grad(set_to_none=True)

        torch.nn.utils.clip_grad_norm_(net_dI.parameters(), 1.0)
        opt_dI.step()
        opt_dI.zero_grad(set_to_none=True)

        torch.nn.utils.clip_grad_norm_(net_dV.parameters(), 1.0)
        opt_dV.step()
        opt_dV.zero_grad(set_to_none=True)

        vals = {k: round(v, 5) for k, v in acc.items()}
        vals["step"] = step_num
        vals["lr_g"] = round(cur_lr_g, 8)
        acc = {k: 0.0 for k in acc}
        history.append(vals)

        if step_num % log_every == 0 or step_num == 1 or step_num == steps:
            alloc_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            res_mb = torch.cuda.max_memory_reserved() / (1024 ** 2)
            print(
                f"[{now_iso()}] [{arm_name}] step {step_num}/{steps} lr_g={cur_lr_g:.2e} "
                f"loss_g={vals['loss_g']:.4f} perc={vals['loss_perc']:.4f} sync={vals['loss_sync']:.4f} "
                f"dI={vals['loss_dI']:.4f} dV={vals['loss_dV']:.4f} "
                f"vram_alloc={alloc_mb:.1f}MiB vram_res={res_mb:.1f}MiB",
                flush=True,
            )

        if step_num in (300, 600, 900, steps):
            save_p = ckpt_dir / f"step_{step_num:04d}.pth"
            torch.save({
                "step": step_num,
                "arm": arm_name,
                "rank": rank,
                "alpha": alpha,
                "frontend_mode": frontend_mode,
                "gate_mode": gate_mode,
                "lora": model.lora_state_dict(),
            }, save_p)

        if step_num >= steps:
            break

    cur_bb_sd = model.frozen_backbone_state_dict()
    frozen_backbone_max_diff = max(
        float((cur_bb_sd[k].float() - init_backbone_sd[k].float()).abs().max().item())
        for k in init_backbone_sd
    )
    max_bn_running_diff = max(
        float((cur_bb_sd[k].float() - init_backbone_sd[k].float()).abs().max().item())
        for k in init_backbone_sd
        if "running_mean" in k or "running_var" in k
    )
    assert frozen_backbone_max_diff == 0.0, f"Frozen backbone mutated! {frozen_backbone_max_diff}"
    assert max_bn_running_diff == 0.0, f"Frozen BN stats mutated! {max_bn_running_diff}"

    cur_lora_sd = model.lora_state_dict()
    group_moves = {}
    for grp in TOP_LEVEL_GROUPS:
        prefix = f"backbone.{grp}."
        diffs = [
            float((cur_lora_sd[k].float() - init_lora_sd[k].float()).abs().max().item())
            for k in cur_lora_sd
            if k.startswith(prefix)
        ]
        group_moves[grp] = round(max(diffs) if diffs else 0.0, 7)
    assert all(v > 0.0 for v in group_moves.values()), f"Zero-update LoRA group detected: {group_moves}"

    elapsed = round(time.time() - t0, 3)
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)
    summary = {
        "arm": arm_name,
        "frontend_mode": frontend_mode,
        "gate_mode": gate_mode,
        "rank": rank,
        "alpha": alpha,
        "wrapped_layers": len(model.wrapped_layers),
        "trainable_params": trainable_count,
        "backbone_params": total_bb_params,
        "trainable_pct": round(100.0 * trainable_count / total_bb_params, 3),
        "frozen_backbone_max_diff": frozen_backbone_max_diff,
        "max_bn_running_diff": max_bn_running_diff,
        "lora_group_max_param_deltas": group_moves,
        "steps": step_num,
        "const_steps": const_steps,
        "min_lr_ratio": min_lr_ratio,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "lr_g": lr_g,
        "lr_d": lr_d,
        "elapsed_seconds": elapsed,
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "first_step": history[0] if history else None,
        "last_step": history[-1] if history else None,
        "final_ckpt": str(ckpt_dir / f"step_{step_num:04d}.pth"),
    }
    (ckpt_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    del cur_bb_sd, init_backbone_sd, cur_lora_sd, init_lora_sd, opt_g, opt_dI, opt_dV, model, net_dI, net_dV, net_vgg, net_lipsync
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def ssim_patch(img1: np.ndarray, img2: np.ndarray) -> float:
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(x, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(y, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2
    sig1_sq = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu1_sq
    sig2_sq = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu2_sq
    sig12 = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu12
    num = (2.0 * mu12 + c1) * (2.0 * sig12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def tenengrad(gray: np.ndarray) -> float:
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def lap_var(gray: np.ndarray) -> float:
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    return float(np.var(lap))


def normalized_mouth_opening(lms) -> float:
    p_top = np.array([lms[INNER_TOP_IDX].x, lms[INNER_TOP_IDX].y], dtype=np.float64)
    p_bot = np.array([lms[INNER_BOTTOM_IDX].x, lms[INNER_BOTTOM_IDX].y], dtype=np.float64)
    p_lc = np.array([lms[LEFT_CORNER_IDX].x, lms[LEFT_CORNER_IDX].y], dtype=np.float64)
    p_rc = np.array([lms[RIGHT_CORNER_IDX].x, lms[RIGHT_CORNER_IDX].y], dtype=np.float64)
    p_le = np.array([lms[LEFT_EYE_OUTER].x, lms[LEFT_EYE_OUTER].y], dtype=np.float64)
    p_re = np.array([lms[RIGHT_EYE_OUTER].x, lms[RIGHT_EYE_OUTER].y], dtype=np.float64)

    mouth_vec = p_rc - p_lc
    mouth_w = float(np.linalg.norm(mouth_vec))
    eye_w = float(np.linalg.norm(p_re - p_le))
    scale = max(eye_w, mouth_w, 1e-6)
    if mouth_w > 1e-6:
        unit_tan = mouth_vec / mouth_w
        normal = np.array([-unit_tan[1], unit_tan[0]], dtype=np.float64)
        open_dist = abs(float(np.dot(p_bot - p_top, normal)))
    else:
        open_dist = float(np.linalg.norm(p_bot - p_top))
    return open_dist / scale


def paste_back_crop(
    full_bgr: np.ndarray,
    gen_rgb_u8: np.ndarray,
    lms_orig_t: np.ndarray,
    crop_box: np.ndarray,
    pad: int,
    abs_yaw: float,
    frontend_mode: str,
) -> np.ndarray:
    h, w = full_bgr.shape[:2]
    x0, y0, x1, y1, r = [int(v) for v in crop_box]
    cw, ch = x1 - x0, y1 - y0
    padded = cv2.copyMakeBorder(full_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    h_pad, w_pad = padded.shape[:2]
    gen_resized_bgr = cv2.resize(cv2.cvtColor(gen_rgb_u8, cv2.COLOR_RGB2BGR), (cw, ch), interpolation=cv2.INTER_LINEAR)

    gua = max(3, int(r / 2.8))

    def calc_alpha_orig() -> np.ndarray:
        pts_pad = np.rint(lms_orig_t).astype(np.int32) + pad
        hull = ConvexHull(pts_pad)
        face_mask = np.ones((h_pad, w_pad, 3), dtype=np.float32)
        cv2.fillPoly(face_mask, [pts_pad[hull.vertices]], color=(0.0, 0.0, 0.0))
        face_mask = (face_mask > 0).astype(np.float32)

        sq_mask = np.ones((h_pad, w_pad, 3), dtype=np.float32)
        sq_mask[y0 + gua:y1 - gua, x0 + gua:x1 - gua, :] = 0.0
        blend_out = ((face_mask + sq_mask) > 0).astype(np.float32)
        blend_out = cv2.blur(blend_out, (gua, gua))
        return 1.0 - blend_out[y0:y1, x0:x1, :]

    def calc_alpha_asym() -> np.ndarray:
        lms_crop = np.empty_like(lms_orig_t, dtype=np.float64)
        lms_crop[:, 0] = (lms_orig_t[:, 0] + pad - x0) * (320.0 / float(cw))
        lms_crop[:, 1] = (lms_orig_t[:, 1] + pad - y0) * (416.0 / float(ch))
        m_bin = compute_compact_asym_mask(lms_crop)
        m_dil = cv2.dilate(m_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))).astype(np.float32)
        k_blur = max(5, (gua // 2) | 1)
        alpha_320 = cv2.GaussianBlur(m_dil, (k_blur, k_blur), 0)
        return cv2.resize(alpha_320, (cw, ch), interpolation=cv2.INTER_LINEAR)[:, :, None]

    if frontend_mode == "original":
        alpha_gen = calc_alpha_orig()
    else:
        w_t = smoothstep_np(abs_yaw)
        if w_t <= 1e-6:
            alpha_gen = calc_alpha_orig()
        elif w_t >= 1.0 - 1e-6:
            alpha_gen = calc_alpha_asym()
        else:
            alpha_gen = (1.0 - w_t) * calc_alpha_orig() + w_t * calc_alpha_asym()

    orig_patch = padded[y0:y1, x0:x1, :].astype(np.float32)
    blended = orig_patch * (1.0 - alpha_gen) + gen_resized_bgr.astype(np.float32) * alpha_gen
    padded[y0:y1, x0:x1, :] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return padded[pad:pad + h, pad:pad + w, :]


def build_gt_facemesh_cache(val_entries: list) -> dict:
    """Run MediaPipe FaceMesh once on GT full frames to avoid redundant GT inference across arms."""
    t0 = time.time()
    cache = {}
    face_mesh = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )
    try:
        for ent in val_entries:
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
    print(f"[{now_iso()}] Built GT FaceMesh cache for {len(val_entries)} clips in {time.time() - t0:.1f}s", flush=True)
    return cache


def aggregate_clip_results(rows: list) -> dict:
    def agg_bucket(sub: list) -> dict:
        if not sub:
            return {"clips": 0}
        out = {"clips": len(sub)}
        for k in (
            "mean_gate_w", "mouth_open_mae", "mouth_tenengrad_ratio", "mouth_laplacian_ratio",
            "mouth_ssim", "mouth_psnr", "mouth_l1", "syncnet_score", "gen_face_det_rate", "mouth_temp_diff_ratio"
        ):
            vals = [r[k] for r in sub if math.isfinite(r[k])]
            out[k] = round(float(np.mean(vals)), 5) if vals else None
        return out

    buckets = {b: agg_bucket([r for r in rows if r["bucket"] == b]) for b in ("gt_45", "30_45", "le_15", "hdtf_frontal")}
    return {
        "overall_celebvhq": agg_bucket([r for r in rows if r["bucket"] != "hdtf_frontal"]),
        "by_bucket": buckets,
    }


@torch.no_grad()
def evaluate_arm(
    arm_name: str,
    net_g_frozen: Path,
    syncnet_ckpt: Path,
    val_entries: list,
    gt_cache: dict,
    lora_ckpt: Path = None,
    frontend_mode_override: str = None,
    gate_mode_override: str = None,
    eval_cache_dir: Path = None,
    seed: int = 456,
    eval_bs: int = 16,
) -> dict:
    if eval_cache_dir is not None:
        cache_p = eval_cache_dir / f"{arm_name}.json"
        if cache_p.exists():
            print(f"[{now_iso()}] Reusing cached eval for {arm_name}: {cache_p}", flush=True)
            return json.loads(cache_p.read_text(encoding="utf-8"))

    t0 = time.time()
    if lora_ckpt is None:
        frontend_mode = frontend_mode_override or "original"
        gate_mode = "frozen_orig"
        model = IPTalker(3, 15, 29).cuda()
        model.load_state_dict(load_net_g_sd(net_g_frozen), strict=True)
        model.eval()
        ckpt_str = str(net_g_frozen)
        print(f"[{now_iso()}] Evaluating {arm_name} (frozen original) on {len(val_entries)} clips...", flush=True)
    else:
        ckpt = torch.load(lora_ckpt, map_location="cpu")
        frontend_mode = frontend_mode_override or ckpt.get("frontend_mode", "pa")
        gate_mode = gate_mode_override or ckpt.get("gate_mode", "smoothstep")
        model = build_pa_lora_model(net_g_frozen, rank=int(ckpt["rank"]), alpha=float(ckpt["alpha"]), gate_mode=gate_mode)
        model.load_lora_state_dict(ckpt["lora"])
        model.eval()
        ckpt_str = str(lora_ckpt)
        print(
            f"[{now_iso()}] Evaluating {arm_name} ({lora_ckpt.parent.name}/{lora_ckpt.name}, "
            f"frontend={frontend_mode}, gate={gate_mode}) on {len(val_entries)} clips...",
            flush=True,
        )

    net_lipsync = SyncNetPerception(str(syncnet_ckpt)).cuda().eval()
    face_mesh = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    )

    clip_results = []
    try:
        for c_idx, ent in enumerate(val_entries):
            cdir = Path(ent["clip_dir"])
            meta = np.load(cdir / "meta.npz")
            ds = np.load(cdir / "ds.npy")
            usable_t = ent["usable_t"]
            lms_crop = meta["lms_crop"]
            lms_orig = meta["lms_orig"]
            yaws = meta["yaws"]
            crop_boxes = meta["crop_boxes"]
            pad = int(meta["pad"])
            ds_pad = np.pad(ds[:usable_t], ((2, 2), (0, 0)), mode="edge")

            rng = random.Random(seed + c_idx)
            ref_indices = pick_five_refs(usable_t, (-1, -1), rng)
            ref_imgs = []
            ref_mouths = []
            for r_idx in ref_indices:
                bgr = cv2.imread(str(cdir / "face_crops" / f"{r_idx:06d}.jpg"))
                rgb01 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                rm = extract_ref_mouth_by_mode(rgb01, lms_crop[r_idx], abs(float(yaws[r_idx])), frontend_mode)
                ref_imgs.append(rgb01)
                ref_mouths.append(rm)
            ref_t = torch.from_numpy(np.concatenate(ref_imgs, axis=2)).permute(2, 0, 1).unsqueeze(0).float().cuda()
            rm_t = torch.from_numpy(np.stack(ref_mouths, axis=0)).permute(0, 3, 1, 2).unsqueeze(0).float().cuda()

            gt_crops_u8 = [
                cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB)
                for t in range(usable_t)
            ]

            gen_crops_u8 = []
            gate_weights = []
            for s in range(0, usable_t, eval_bs):
                e = min(usable_t, s + eval_bs)
                bs = e - s
                msk_list, ds_list, ay_list = [], [], []
                for t in range(s, e):
                    rgb01 = gt_crops_u8[t].astype(np.float32) / 255.0
                    ay = abs(float(yaws[t]))
                    if gate_mode == "smoothstep":
                        gate_weights.append(smoothstep_np(ay))
                    elif gate_mode == "always_one":
                        gate_weights.append(1.0)
                    else:
                        gate_weights.append(0.0)
                    m_bin = compute_mask_by_mode(lms_crop[t], ay, frontend_mode)
                    masked = rgb01.copy()
                    masked[m_bin > 0] = 0.0
                    msk_list.append(masked)
                    ds_list.append(ds_pad[t:t + 5])
                    ay_list.append(ay)

                msk_t = torch.from_numpy(np.stack(msk_list, axis=0)).permute(0, 3, 1, 2).float().cuda()
                ds_t = torch.from_numpy(np.stack(ds_list, axis=0)).permute(0, 2, 1).float().cuda()
                if lora_ckpt is None:
                    out = model(msk_t, ref_t.expand(bs, -1, -1, -1), rm_t.expand(bs, -1, -1, -1, -1), ds_t)
                else:
                    ay_t = torch.tensor(ay_list, dtype=torch.float32, device=msk_t.device)
                    out = model(msk_t, ref_t.expand(bs, -1, -1, -1), rm_t.expand(bs, -1, -1, -1, -1), ds_t, ay_t)
                out_u8 = np.clip(np.rint(out.permute(0, 2, 3, 1).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
                gen_crops_u8.extend(list(out_u8))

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
            gt_clip_cache = gt_cache[ent["clip_id"]]
            for t in range(0, usable_t, 2):
                eval_frames_n += 1
                full_gt = cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg"))
                full_gen = paste_back_crop(
                    full_gt, gen_crops_u8[t], lms_orig[t], crop_boxes[t], pad, abs(float(yaws[t])), frontend_mode
                )
                r_gn = face_mesh.process(cv2.cvtColor(full_gen, cv2.COLOR_BGR2RGB))
                ok_gn = bool(r_gn.multi_face_landmarks)
                if ok_gn:
                    det_gen += 1
                ok_gt, o_gt = gt_clip_cache[t]
                if ok_gt and ok_gn and o_gt is not None:
                    o_gn = normalized_mouth_opening(r_gn.multi_face_landmarks[0].landmark)
                    open_errs.append(abs(o_gn - o_gt))

            temp_ratio = float(np.mean(diff_gen_temp) / max(float(np.mean(diff_gt_temp)), 1e-6)) if diff_gen_temp else float("nan")
            clip_results.append({
                "clip_id": ent["clip_id"],
                "bucket": ent["angle_bucket_p90"],
                "in_probe_val": bool(ent.get("in_probe_val", False)),
                "usable_t": usable_t,
                "mean_gate_w": float(np.mean(gate_weights)) if gate_weights else 0.0,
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
            if (c_idx + 1) % 50 == 0 or (c_idx + 1) == len(val_entries):
                print(f"[{now_iso()}]   [{arm_name}] eval clip {c_idx + 1}/{len(val_entries)}", flush=True)
    finally:
        face_mesh.close()
        del model, net_lipsync
        gc.collect()
        torch.cuda.empty_cache()

    full_agg = aggregate_clip_results(clip_results)
    probe_rows = [r for r in clip_results if r["in_probe_val"]]
    probe_agg = aggregate_clip_results(probe_rows) if probe_rows else None

    res = {
        "arm": arm_name,
        "frontend_mode": frontend_mode,
        "gate_mode": gate_mode,
        "ckpt_path": ckpt_str,
        "elapsed_seconds": round(time.time() - t0, 3),
        "overall_celebvhq": full_agg["overall_celebvhq"],
        "by_bucket": full_agg["by_bucket"],
        "probe_val_50": probe_agg,
        "per_clip": clip_results,
    }
    if eval_cache_dir is not None:
        eval_cache_dir.mkdir(parents=True, exist_ok=True)
        (eval_cache_dir / f"{arm_name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{now_iso()}] Finished eval {arm_name} in {res['elapsed_seconds']}s: overall={res['overall_celebvhq']}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "phase_a", "phase_b_train", "phase_b_eval"], required=True)
    parser.add_argument("--manifest-path", type=Path, default=Path("data/full_manifest_v1.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("runs/EXP-20261126-01"))
    parser.add_argument("--models-ckpt", type=Path, default=Path("weights/IPTalker_checkpoint.models_only.pth"))
    parser.add_argument("--net-g-frozen", type=Path, default=Path("weights/IPTalker_checkpoint.net_g.pth"))
    parser.add_argument("--syncnet-ckpt", type=Path, default=Path("weights/syncnet_256mouth.pth"))
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--const-steps", type=int, default=600)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lr-d", type=float, default=5e-5)
    parser.add_argument("--eval-bs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=456)
    args = parser.parse_args()

    res_dir = args.exp_dir / "results"
    eval_cache_dir = res_dir / "eval_cache"
    res_dir.mkdir(parents=True, exist_ok=True)
    eval_cache_dir.mkdir(parents=True, exist_ok=True)
    (args.exp_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (args.exp_dir / "logs").mkdir(parents=True, exist_ok=True)

    train_entries = load_clip_entries(args.manifest_path, "train_ok")
    val_entries = load_clip_entries(args.manifest_path, "val_ok")
    probe_val_entries = [e for e in val_entries if e.get("in_probe_val")]
    print(
        f"[{now_iso()}] Loaded train_entries={len(train_entries)}, val_entries={len(val_entries)}, "
        f"probe_val_entries={len(probe_val_entries)}",
        flush=True,
    )

    tr_yt = {e["ytb_id"] for e in train_entries}
    va_yt = {e["ytb_id"] for e in val_entries}
    assert not (tr_yt & va_yt), f"ytb_id overlap: {tr_yt & va_yt}"
    assert len(probe_val_entries) == 50, f"Expected 50 probe_val_entries, got {len(probe_val_entries)}"

    if args.mode == "smoke":
        pre_check = verify_identity_against_backbone(
            args.net_g_frozen, val_entries, rank=args.rank, alpha=args.alpha, frontend_mode="pa", gate_mode="smoothstep"
        )
        smoke_ckpt_dir = args.exp_dir / "checkpoints" / "smoke"
        smoke_res = train_pa_lora_arm(
            "smoke_pa_lora_full", rank=args.rank, alpha=args.alpha, frontend_mode="pa", gate_mode="smoothstep",
            steps=10, batch_size=args.batch_size, grad_accum=args.grad_accum,
            lr_g=args.lr, lr_d=args.lr_d, seed=args.seed,
            entries=train_entries, models_ckpt=args.models_ckpt, syncnet_ckpt=args.syncnet_ckpt,
            ckpt_dir=smoke_ckpt_dir, const_steps=600, min_lr_ratio=args.min_lr_ratio, log_every=1,
        )
        post_check = verify_identity_against_backbone(
            args.net_g_frozen, val_entries, rank=args.rank, alpha=args.alpha,
            frontend_mode="pa", gate_mode="smoothstep", lora_ckpt=smoke_ckpt_dir / "step_0010.pth",
        )
        smoke_res["pre_train_identity_check"] = pre_check
        smoke_res["post_train_identity_check"] = post_check
        (res_dir / "smoke_summary.json").write_text(json.dumps(smoke_res, ensure_ascii=False, indent=2), encoding="utf-8")
        print("SMOKE_FULL SUMMARY:", json.dumps(smoke_res, ensure_ascii=False, indent=2), flush=True)
        return

    if args.mode == "phase_a":
        pre_check = verify_identity_against_backbone(
            args.net_g_frozen, val_entries, rank=args.rank, alpha=args.alpha, frontend_mode="pa", gate_mode="smoothstep"
        )
        ckpt_dir = args.exp_dir / "checkpoints" / "pa_lora_full"
        train_sum = train_pa_lora_arm(
            "pa_lora_full", rank=args.rank, alpha=args.alpha, frontend_mode="pa", gate_mode="smoothstep",
            steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
            lr_g=args.lr, lr_d=args.lr_d, seed=args.seed,
            entries=train_entries, models_ckpt=args.models_ckpt, syncnet_ckpt=args.syncnet_ckpt,
            ckpt_dir=ckpt_dir, const_steps=args.const_steps, min_lr_ratio=args.min_lr_ratio, log_every=20,
        )
        post_check = verify_identity_against_backbone(
            args.net_g_frozen, val_entries, rank=args.rank, alpha=args.alpha,
            frontend_mode="pa", gate_mode="smoothstep", lora_ckpt=ckpt_dir / f"step_{args.steps:04d}.pth",
        )
        gt_probe_cache = build_gt_facemesh_cache(probe_val_entries)
        ev_600 = evaluate_arm(
            "pa_lora_full_step0600_probe50", args.net_g_frozen, args.syncnet_ckpt, probe_val_entries, gt_probe_cache,
            lora_ckpt=ckpt_dir / "step_0600.pth", eval_cache_dir=eval_cache_dir, seed=args.seed, eval_bs=args.eval_bs,
        )
        ev_1200 = evaluate_arm(
            f"pa_lora_full_step{args.steps:04d}_probe50", args.net_g_frozen, args.syncnet_ckpt, probe_val_entries, gt_probe_cache,
            lora_ckpt=ckpt_dir / f"step_{args.steps:04d}.pth", eval_cache_dir=eval_cache_dir, seed=args.seed, eval_bs=args.eval_bs,
        )
        phase_a_out = {
            "experiment": "EXP-20261126-01",
            "phase": "phase_a_probe50",
            "generated_at": now_iso(),
            "train_clips": len(train_entries),
            "probe_val_clips": len(probe_val_entries),
            "pre_train_identity_check": pre_check,
            "post_train_identity_check": post_check,
            "train_summary": train_sum,
            "arms": {
                "pa_lora_full_step0600_probe50": {k: v for k, v in ev_600.items() if k != "per_clip"},
                f"pa_lora_full_step{args.steps:04d}_probe50": {k: v for k, v in ev_1200.items() if k != "per_clip"},
            },
        }
        (res_dir / "eval_phase_a_probe50.json").write_text(json.dumps(phase_a_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("PHASE_A SUMMARY:", json.dumps(phase_a_out, ensure_ascii=False, indent=2), flush=True)
        return

    if args.mode == "phase_b_train":
        train_sums = {}
        ckpt_nofe = args.exp_dir / "checkpoints" / "ablation_no_frontend"
        train_sums["ablation_no_frontend"] = train_pa_lora_arm(
            "ablation_no_frontend", rank=args.rank, alpha=args.alpha, frontend_mode="original", gate_mode="smoothstep",
            steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
            lr_g=args.lr, lr_d=args.lr_d, seed=args.seed,
            entries=train_entries, models_ckpt=args.models_ckpt, syncnet_ckpt=args.syncnet_ckpt,
            ckpt_dir=ckpt_nofe, const_steps=args.const_steps, min_lr_ratio=args.min_lr_ratio, log_every=20,
        )
        post_nofe = verify_identity_against_backbone(
            args.net_g_frozen, val_entries, rank=args.rank, alpha=args.alpha,
            frontend_mode="original", gate_mode="smoothstep", lora_ckpt=ckpt_nofe / f"step_{args.steps:04d}.pth",
            enforce_frontal_zero=True,
        )

        ckpt_nogate = args.exp_dir / "checkpoints" / "ablation_no_gate"
        train_sums["ablation_no_gate"] = train_pa_lora_arm(
            "ablation_no_gate", rank=args.rank, alpha=args.alpha, frontend_mode="pa", gate_mode="always_one",
            steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum,
            lr_g=args.lr, lr_d=args.lr_d, seed=args.seed,
            entries=train_entries, models_ckpt=args.models_ckpt, syncnet_ckpt=args.syncnet_ckpt,
            ckpt_dir=ckpt_nogate, const_steps=args.const_steps, min_lr_ratio=args.min_lr_ratio, log_every=20,
        )
        post_nogate = verify_identity_against_backbone(
            args.net_g_frozen, val_entries, rank=args.rank, alpha=args.alpha,
            frontend_mode="pa", gate_mode="always_one", lora_ckpt=ckpt_nogate / f"step_{args.steps:04d}.pth",
            enforce_frontal_zero=False,
        )

        pb_out = {
            "experiment": "EXP-20261126-01",
            "phase": "phase_b_train",
            "generated_at": now_iso(),
            "post_train_identity_checks": {
                "ablation_no_frontend": post_nofe,
                "ablation_no_gate": post_nogate,
            },
            "train_summaries": train_sums,
        }
        (res_dir / "phase_b_train_summary.json").write_text(json.dumps(pb_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("PHASE_B_TRAIN SUMMARY:", json.dumps(pb_out, ensure_ascii=False, indent=2), flush=True)
        return

    # phase_b_eval: unified evaluation of 5 arms on full val_ok
    gt_full_cache = build_gt_facemesh_cache(val_entries)
    arm_specs = [
        ("arm0_frozen_orig_fullval", None, "original", "frozen_orig"),
        ("ablation_no_frontend_step1200_fullval", args.exp_dir / "checkpoints" / "ablation_no_frontend" / f"step_{args.steps:04d}.pth", "original", "smoothstep"),
        ("ablation_no_gate_step1200_fullval", args.exp_dir / "checkpoints" / "ablation_no_gate" / f"step_{args.steps:04d}.pth", "pa", "always_one"),
        ("pa_lora_full_step0600_fullval", args.exp_dir / "checkpoints" / "pa_lora_full" / "step_0600.pth", "pa", "smoothstep"),
        (f"pa_lora_full_step{args.steps:04d}_fullval", args.exp_dir / "checkpoints" / "pa_lora_full" / f"step_{args.steps:04d}.pth", "pa", "smoothstep"),
    ]
    eval_results = {}
    for arm_name, ckpt_p, fe_m, g_m in arm_specs:
        eval_results[arm_name] = evaluate_arm(
            arm_name, args.net_g_frozen, args.syncnet_ckpt, val_entries, gt_full_cache,
            lora_ckpt=ckpt_p, frontend_mode_override=fe_m, gate_mode_override=g_m,
            eval_cache_dir=eval_cache_dir, seed=args.seed, eval_bs=args.eval_bs,
        )

    train_summaries = {}
    for arm_dir_name in ("pa_lora_full", "ablation_no_frontend", "ablation_no_gate"):
        ts_p = args.exp_dir / "checkpoints" / arm_dir_name / "train_summary.json"
        if ts_p.exists():
            train_summaries[arm_dir_name] = json.loads(ts_p.read_text(encoding="utf-8"))

    summary = {
        "experiment": "EXP-20261126-01",
        "generated_at": now_iso(),
        "train_clips": len(train_entries),
        "val_clips": len(val_entries),
        "probe_val_clips": len(probe_val_entries),
        "train_summaries": train_summaries,
        "arms": {k: {fk: fv for fk, fv in v.items() if fk != "per_clip"} for k, v in eval_results.items()},
    }
    full_eval = {
        "summary": summary,
        "per_clip": {k: v["per_clip"] for k, v in eval_results.items()},
    }
    (res_dir / "eval_full_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (res_dir / "eval_full_per_clip.json").write_text(json.dumps(full_eval, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
