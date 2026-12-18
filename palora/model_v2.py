#!/usr/bin/env python3
"""PA-LoRA v2 Pillar B: Audio-Frozen, Explicit 4th-Channel Mask,
and Appearance/Pose-Decoupled Internal Low-Rank Adaptation."""

from __future__ import annotations

import os
import copy
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

UPSTREAM_DIR = Path(os.environ.get("IPTALKER_DIR", "third_party/IPTalker"))
if str(UPSTREAM_DIR) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_DIR))

from model.IPTalker import IPTalker  # noqa: E402


APPEARANCE_PREFIXES = (
    "source_in_conv",
    "ref_in_conv",
    "spade_decoder.1.up_0",
    "spade_decoder.1.up_1",
    "spade_decoder.1.conv_img",
)
AUDIO_PREFIXES = ("audio_encoder",)
TOKEN_TRANSFORMER_PREFIXES = ("token_fusion", "transformer_encoder")


def strip_module_prefix(state_dict: dict) -> dict:
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state_dict.items()}


def load_net_g_sd(ckpt_path: Path) -> dict:
    raw = torch.load(ckpt_path, map_location="cpu")
    if "state_dict" in raw and "net_g" in raw["state_dict"]:
        return strip_module_prefix(raw["state_dict"]["net_g"])
    if "net_g" in raw:
        return strip_module_prefix(raw["net_g"])
    return strip_module_prefix(raw)


def smoothstep_torch(val: torch.Tensor, t0: float, t1: float) -> torch.Tensor:
    u = torch.clamp((val - float(t0)) / max(1e-6, float(t1 - t0)), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


class DualGateContext:
    """Holds per-forward gates g_pose, g_app (shape (N,)) and optional binary mask (N, 1, 416, 320)."""

    def __init__(self):
        self.g_pose: torch.Tensor | None = None
        self.g_app: torch.Tensor | None = None
        self.mask_bin: torch.Tensor | None = None


class _DualGatedLoRABase(nn.Module):
    def __init__(self, base: nn.Module, gate_ctx: DualGateContext, branch: str, rank: int, alpha: float):
        super().__init__()
        assert branch in ("pose", "app")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.gate_ctx = gate_ctx
        self.branch = branch
        self.scale = float(alpha) / float(rank)

    def _get_gate(self, batch_dim: int) -> torch.Tensor:
        g = self.gate_ctx.g_pose if self.branch == "pose" else self.gate_ctx.g_app
        if g is None:
            raise RuntimeError(f"DualGateContext.{self.branch} gate must be set before forward")
        if batch_dim == g.shape[0]:
            return g
        if batch_dim == g.shape[0] * 5:
            return g.repeat_interleave(5, dim=0)
        raise RuntimeError(f"Batch mismatch in LoRA gate ({self.branch}): N={batch_dim}, gate N={g.shape[0]}")

    def _apply_gate(self, g_use: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        view_shape = (g_use.shape[0],) + (1,) * (delta.ndim - 1)
        return g_use.view(view_shape) * (self.scale * delta)


class DualGatedLoRAConv2d(_DualGatedLoRABase):
    def __init__(self, base: nn.Conv2d, gate_ctx: DualGateContext, branch: str, rank: int, alpha: float):
        super().__init__(base, gate_ctx, branch, rank, alpha)
        assert base.groups == 1
        r_eff = min(rank, base.in_channels, base.out_channels)
        self.lora_A = nn.Conv2d(
            base.in_channels, r_eff, kernel_size=base.kernel_size, stride=base.stride,
            padding=base.padding, dilation=base.dilation, bias=False,
        )
        self.lora_B = nn.Conv2d(r_eff, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        g_use = self._get_gate(x.shape[0])
        if (not torch.is_grad_enabled()) and bool(torch.all(g_use <= 1e-6)):
            return base_out
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(g_use, delta)


class DualGatedLoRAConvTranspose2d(_DualGatedLoRABase):
    def __init__(self, base: nn.ConvTranspose2d, gate_ctx: DualGateContext, branch: str, rank: int, alpha: float):
        super().__init__(base, gate_ctx, branch, rank, alpha)
        assert base.groups == 1
        r_eff = min(rank, base.in_channels, base.out_channels)
        self.lora_A = nn.Conv2d(base.in_channels, r_eff, kernel_size=1, bias=False)
        self.lora_B = nn.ConvTranspose2d(
            r_eff, base.out_channels, kernel_size=base.kernel_size, stride=base.stride,
            padding=base.padding, output_padding=base.output_padding, dilation=base.dilation, bias=False,
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        g_use = self._get_gate(x.shape[0])
        if (not torch.is_grad_enabled()) and bool(torch.all(g_use <= 1e-6)):
            return base_out
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(g_use, delta)


class DualGatedLoRAConv1d(_DualGatedLoRABase):
    def __init__(self, base: nn.Conv1d, gate_ctx: DualGateContext, branch: str, rank: int, alpha: float):
        super().__init__(base, gate_ctx, branch, rank, alpha)
        assert base.groups == 1
        r_eff = min(rank, base.in_channels, base.out_channels)
        self.lora_A = nn.Conv1d(
            base.in_channels, r_eff, kernel_size=base.kernel_size, stride=base.stride,
            padding=base.padding, dilation=base.dilation, bias=False,
        )
        self.lora_B = nn.Conv1d(r_eff, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        g_use = self._get_gate(x.shape[0])
        if (not torch.is_grad_enabled()) and bool(torch.all(g_use <= 1e-6)):
            return base_out
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(g_use, delta)


class DualGatedLoRALinear(_DualGatedLoRABase):
    def __init__(self, base: nn.Linear, gate_ctx: DualGateContext, branch: str, rank: int, alpha: float):
        super().__init__(base, gate_ctx, branch, rank, alpha)
        r_eff = min(rank, base.in_features, base.out_features)
        self.lora_A = nn.Linear(base.in_features, r_eff, bias=False)
        self.lora_B = nn.Linear(r_eff, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        g_use = self._get_gate(x.shape[0])
        if (not torch.is_grad_enabled()) and bool(torch.all(g_use <= 1e-6)):
            return base_out
        delta = self.lora_B(self.lora_A(x))
        return base_out + self._apply_gate(g_use, delta)


class ZeroInitMask4ConvWrapper(nn.Module):
    """Wraps source_in_conv.0.conv with a zero-initialized 1-channel explicit binary mask conv (~3.1K params)."""

    def __init__(self, inner_module: nn.Module, gate_ctx: DualGateContext, branch: str = "app"):
        super().__init__()
        self.inner = inner_module
        self.gate_ctx = gate_ctx
        self.branch = branch
        self.mask_conv = nn.Conv2d(1, 64, kernel_size=7, padding=3, bias=False)
        nn.init.zeros_(self.mask_conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.inner(x)
        m = self.gate_ctx.mask_bin
        if m is None:
            return out
        g = self.gate_ctx.g_pose if self.branch == "pose" else self.gate_ctx.g_app
        if g is None:
            raise RuntimeError("DualGateContext gate must be set before Mask4 forward")
        if (not torch.is_grad_enabled()) and bool(torch.all(g <= 1e-6)):
            return out
        return out + g.view(-1, 1, 1, 1) * self.mask_conv(m)


def _matches_any(full_name: str, prefixes: tuple[str, ...]) -> bool:
    return any(full_name == p or full_name.startswith(p + ".") for p in prefixes)


def inject_palora_v2(
    module: nn.Module,
    gate_ctx: DualGateContext,
    rank_pose: int,
    alpha_pose: float,
    rank_app: int,
    alpha_app: float,
    freeze_audio: bool,
    freeze_token_transformer: bool,
    decouple_app: bool,
    prefix: str = "",
) -> dict[str, list[str]]:
    wrapped = {"pose": [], "app": []}
    for child_name, child in list(module.named_children()):
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        if full_name.endswith("self_attn.out_proj"):
            continue
        if freeze_audio and _matches_any(full_name, AUDIO_PREFIXES):
            continue
        if freeze_token_transformer and _matches_any(full_name, TOKEN_TRANSFORMER_PREFIXES):
            continue

        is_app = decouple_app and _matches_any(full_name, APPEARANCE_PREFIXES)
        branch = "app" if is_app else "pose"
        rk = rank_app if is_app else rank_pose
        al = alpha_app if is_app else alpha_pose

        if isinstance(child, nn.Conv2d):
            setattr(module, child_name, DualGatedLoRAConv2d(child, gate_ctx, branch, rk, al))
            wrapped[branch].append(full_name)
        elif isinstance(child, nn.ConvTranspose2d):
            setattr(module, child_name, DualGatedLoRAConvTranspose2d(child, gate_ctx, branch, rk, al))
            wrapped[branch].append(full_name)
        elif isinstance(child, nn.Conv1d):
            setattr(module, child_name, DualGatedLoRAConv1d(child, gate_ctx, branch, rk, al))
            wrapped[branch].append(full_name)
        elif isinstance(child, nn.Linear):
            setattr(module, child_name, DualGatedLoRALinear(child, gate_ctx, branch, rk, al))
            wrapped[branch].append(full_name)
        else:
            sub = inject_palora_v2(
                child, gate_ctx, rank_pose, alpha_pose, rank_app, alpha_app,
                freeze_audio, freeze_token_transformer, decouple_app, full_name,
            )
            wrapped["pose"].extend(sub["pose"])
            wrapped["app"].extend(sub["app"])
    return wrapped


class PALoRAv2IPTalker(nn.Module):
    """PA-LoRA v2 generator with strict SyncBN/spectral_norm locking, audio freezing,
    optional 4th-channel zero-init mask conv, and appearance/pose decoupled gating."""

    def __init__(
        self,
        backbone: IPTalker,
        rank_pose: int = 8,
        alpha_pose: float = 16.0,
        rank_app: int = 4,
        alpha_app: float = 8.0,
        tau0: float = 12.0,
        tau1: float = 40.0,
        freeze_audio: bool = True,
        freeze_token_transformer: bool = True,
        use_mask4: bool = True,
        app_mode: str = "soft_dark_pose",
        dark_lo: float = 10.0,
        dark_hi: float = 45.0,
        dark_ref_l: float = 90.0,
    ):
        super().__init__()
        assert app_mode in ("coupled_pose", "all_yaw", "soft_dark_pose", "always_one_all")
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone_params_count = sum(p.numel() for p in self.backbone.parameters())

        self.gate_ctx = DualGateContext()
        self.rank_pose = int(rank_pose)
        self.alpha_pose = float(alpha_pose)
        self.rank_app = int(rank_app)
        self.alpha_app = float(alpha_app)
        self.tau0 = float(tau0)
        self.tau1 = float(tau1)
        self.freeze_audio = bool(freeze_audio)
        self.freeze_token_transformer = bool(freeze_token_transformer)
        self.use_mask4 = bool(use_mask4)
        self.app_mode = app_mode
        self.dark_lo = float(dark_lo)
        self.dark_hi = float(dark_hi)
        self.dark_ref_l = float(dark_ref_l)

        decouple_app = app_mode in ("all_yaw", "soft_dark_pose")
        self.wrapped_layers = inject_palora_v2(
            self.backbone,
            self.gate_ctx,
            rank_pose=self.rank_pose,
            alpha_pose=self.alpha_pose,
            rank_app=self.rank_app,
            alpha_app=self.alpha_app,
            freeze_audio=self.freeze_audio,
            freeze_token_transformer=self.freeze_token_transformer,
            decouple_app=decouple_app,
        )

        if self.use_mask4:
            mask_branch = "app" if decouple_app else "pose"
            self.backbone.source_in_conv[0].conv = ZeroInitMask4ConvWrapper(
                self.backbone.source_in_conv[0].conv, self.gate_ctx, branch=mask_branch
            )

        if (not self.freeze_token_transformer) and hasattr(self.backbone, "transformer_encoder"):
            if hasattr(self.backbone.transformer_encoder, "enable_nested_tensor"):
                self.backbone.transformer_encoder.enable_nested_tensor = False
            for layer in self.backbone.transformer_encoder.layers:
                layer.activation_relu_or_gelu = 0

        # Exact FP32 gradient checkpointing on SPADEDecoder blocks (cuts training VRAM from ~15 GiB to ~5-6 GiB)
        spade_dec = self.backbone.spade_decoder[1]
        gate_ctx_ref = self.gate_ctx
        for blk_name in ("G_middle_0", "G_middle_1", "G_middle_2", "G_middle_3", "G_middle_4", "G_middle_5", "up_0", "up_1"):
            if hasattr(spade_dec, blk_name):
                blk = getattr(spade_dec, blk_name)
                orig_fwd = blk.forward
                def _make_ckpt_fwd(fn):
                    def _run_with_gates(x_a, seg_a, gp_a, ga_a):
                        old_p, old_a = gate_ctx_ref.g_pose, gate_ctx_ref.g_app
                        gate_ctx_ref.g_pose, gate_ctx_ref.g_app = gp_a, ga_a
                        try:
                            return fn(x_a, seg_a)
                        finally:
                            gate_ctx_ref.g_pose, gate_ctx_ref.g_app = old_p, old_a

                    def _ckpt_fwd(x_in, seg_in):
                        if torch.is_grad_enabled() and (x_in.requires_grad or seg_in.requires_grad):
                            return grad_checkpoint(
                                _run_with_gates, x_in, seg_in, gate_ctx_ref.g_pose, gate_ctx_ref.g_app,
                                use_reentrant=False,
                            )
                        return fn(x_in, seg_in)
                    return _ckpt_fwd
                blk.forward = _make_ckpt_fwd(orig_fwd)

        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def compute_gates(self, abs_yaw: torch.Tensor, face_luma: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        ay = abs_yaw.view(-1).float()
        if self.app_mode == "always_one_all":
            ones = torch.ones_like(ay)
            return ones, ones
        g_pose = smoothstep_torch(ay, self.tau0, self.tau1)
        if self.app_mode == "coupled_pose":
            return g_pose, g_pose
        if self.app_mode == "all_yaw":
            return g_pose, torch.ones_like(g_pose)
        # soft_dark_pose: active when turned laterally OR genuinely dark (8 < L < dark_ref_l - dark_lo),
        # identically 0.0 on bright frontal frames AND on pitch-black fade-in/out frames (L <= 4)!
        if face_luma is None:
            g_app = g_pose
        else:
            luma_f = face_luma.view(-1).float()
            dark_deficit = self.dark_ref_l - luma_f
            g_dark_raw = smoothstep_torch(dark_deficit, self.dark_lo, self.dark_hi)
            non_black = smoothstep_torch(luma_f, 4.0, 12.0)
            g_dark = g_dark_raw * non_black
            g_app = torch.maximum(g_pose, g_dark)
        return g_pose, g_app

    def adapter_state_dict(self) -> dict:
        return {
            k: v.detach().cpu()
            for k, v in self.state_dict().items()
            if ".lora_A." in k or ".lora_B." in k or ".mask_conv." in k
        }

    def frozen_backbone_state_dict(self) -> dict:
        return {
            k: v.detach().cpu()
            for k, v in self.backbone.state_dict().items()
            if ".lora_A." not in k and ".lora_B." not in k and ".mask_conv." not in k
        }

    def load_adapter_state_dict(self, sd: dict) -> None:
        cur = set(self.adapter_state_dict().keys())
        inc = set(sd.keys())
        if cur != inc:
            raise KeyError(f"Adapter state_dict mismatch: missing={len(cur - inc)}, unexpected={len(inc - cur)}")
        self.load_state_dict(sd, strict=False)

    def config_dict(self) -> dict:
        return {
            "rank_pose": self.rank_pose,
            "alpha_pose": self.alpha_pose,
            "rank_app": self.rank_app,
            "alpha_app": self.alpha_app,
            "tau0": self.tau0,
            "tau1": self.tau1,
            "freeze_audio": self.freeze_audio,
            "freeze_token_transformer": self.freeze_token_transformer,
            "use_mask4": self.use_mask4,
            "app_mode": self.app_mode,
            "dark_lo": self.dark_lo,
            "dark_hi": self.dark_hi,
            "dark_ref_l": self.dark_ref_l,
        }

    def forward(
        self,
        source_img: torch.Tensor,
        ref_img: torch.Tensor,
        ref_mouth: torch.Tensor,
        audio_feature: torch.Tensor,
        abs_yaw: torch.Tensor,
        mask_bin: torch.Tensor | None = None,
        face_luma: torch.Tensor | None = None,
    ) -> torch.Tensor:
        g_pose, g_app = self.compute_gates(abs_yaw, face_luma)
        self.gate_ctx.g_pose = g_pose
        self.gate_ctx.g_app = g_app
        self.gate_ctx.mask_bin = mask_bin
        try:
            return self.backbone(source_img, ref_img, ref_mouth, audio_feature)
        finally:
            self.gate_ctx.g_pose = None
            self.gate_ctx.g_app = None
            self.gate_ctx.mask_bin = None


class AdapterEMA:
    """Warmup-started exponential moving average strictly over trainable adapter parameters."""

    def __init__(self, model: PALoRAv2IPTalker, decay: float = 0.985, warmup_steps: int = 300):
        self.decay = float(decay)
        self.warmup_steps = int(warmup_steps)
        self.num_updates = 0
        self.shadow = {k: v.detach().float().clone() for k, v in model.adapter_state_dict().items()}

    @torch.no_grad()
    def update(self, model: PALoRAv2IPTalker, step: int | None = None) -> None:
        cur = model.adapter_state_dict()
        if step is not None and step <= self.warmup_steps:
            for k, v in cur.items():
                self.shadow[k].copy_(v.float())
            return
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in cur.items():
            self.shadow[k].mul_(d).add_(v.float(), alpha=1.0 - d)

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}


def build_palora_v2_from_config(net_g_frozen: Path, cfg: dict) -> PALoRAv2IPTalker:
    backbone = IPTalker(3, 15, 29)
    backbone.load_state_dict(load_net_g_sd(net_g_frozen), strict=True)
    return PALoRAv2IPTalker(backbone, **cfg).cuda()
