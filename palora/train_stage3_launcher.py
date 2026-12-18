#!/usr/bin/env python3
"""EXP-20261214-01 Stage 3: PA-LoRA v2 Full 1,200-step 3-Seed Training,
Complete Single-Factor Causal Ablations, and +/-5 deg Gate Threshold Sensitivity."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXP_S2_REPRO = Path(__file__).resolve().parents[1] / "palora"
if str(EXP_S2_REPRO) not in sys.path:
    sys.path.insert(0, str(EXP_S2_REPRO))

from train_pa_lora import now_iso, train_arm  # noqa: E402

# All Stage 3 presets anchored strictly on Stage 2 G2 winner (B3_token_gated_soft)
STAGE3_PRESETS = {
    "v2_full": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=False, use_mask4=True,
        app_mode="soft_dark_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.2,
    ),
    "S3_wo_audio_freeze": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=False, freeze_token_transformer=False, use_mask4=True,
        app_mode="soft_dark_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.2,
    ),
    "S3_wo_app_decouple": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=8, alpha_app=16.0,
        freeze_audio=True, freeze_token_transformer=False, use_mask4=True,
        app_mode="coupled_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=False, use_ema=True, min_lr_d=0.2,
    ),
    "S3_wo_token_gate": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=True, use_mask4=True,
        app_mode="soft_dark_pose", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.2,
    ),
    "S3_wo_gate": dict(
        rank_pose=8, alpha_pose=16.0, rank_app=4, alpha_app=8.0,
        freeze_audio=True, freeze_token_transformer=False, use_mask4=True,
        app_mode="always_one_all", dark_ref_l=85.0, use_para_sync=True, lambda_sync=0.18,
        use_roi_lab=True, lambda_lab=0.8, lambda_anchor=0.0,
        include_le15=True, use_ema=True, min_lr_d=0.2,
    ),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", type=Path, default=Path("manifests/train_clean_v2_final_manifest.json"))
    parser.add_argument("--models-ckpt", type=Path, default=Path("weights/IPTalker_checkpoint.models_only.pth"))
    parser.add_argument("--syncnet-ckpt", type=Path, default=Path("weights/syncnet_256mouth.pth"))
    parser.add_argument("--exp-dir", type=Path, default=Path("runs/EXP-20261214-01"))
    parser.add_argument("--preset", type=str, required=True, choices=sorted(STAGE3_PRESETS))
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--const-steps", type=int, default=600)
    parser.add_argument("--tau0", type=float, default=12.0)
    parser.add_argument("--tau1", type=float, default=40.0)
    parser.add_argument("--no-para", action="store_true")
    parser.add_argument("--no-cpam", action="store_true")
    parser.add_argument("--seed", type=int, default=456)
    args = parser.parse_args()

    man = json.loads(args.train_manifest.read_text(encoding="utf-8"))
    entries = man["train_clean"]
    print(f"[{now_iso()}] Stage 3 run={args.run_name} preset={args.preset} seed={args.seed} steps={args.steps} const={args.const_steps} tau=[{args.tau0},{args.tau1}] para={not args.no_para} cpam={not args.no_cpam}", flush=True)

    train_arm(
        arm_name=args.run_name,
        preset=STAGE3_PRESETS[args.preset],
        entries=entries,
        models_ckpt=args.models_ckpt,
        syncnet_ckpt=args.syncnet_ckpt,
        ckpt_dir=args.exp_dir / "checkpoints" / args.run_name,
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
