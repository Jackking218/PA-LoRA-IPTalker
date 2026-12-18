#!/usr/bin/env python3
"""Generate publication-quality Fig. 3 (fig6_gt45_extended_benchmark) with DINet & LatentSync 1.6:
  (a) Pooled Extreme-Yaw-60 (n=60) FID_face & FID_full across single-step methods + offline LatentSync 1.6 reference
  (b) Dual-Anchor Relative Gains (vs. MuseTalk v1.5 AND vs. IPTalker Orig) on Extreme-Yaw-60 & Cross-Audio-40
  (c) 2D Sync-Realism Pareto Frontier (FID_face vs. LSE-C) distinguishing single-step real-time vs. 20-step offline diffusion"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

W_IN = 183.0 / 25.4
H_IN = 70.0 / 25.4

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "assets"


def sig_stars(p: float | None) -> str:
    if p is None:
        return ""
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def main() -> None:
    ey = json.loads((DATA_DIR / "p2_extreme_yaw_60_summary.json").read_text(encoding="utf-8"))
    ca = json.loads((DATA_DIR / "p2_cross_audio_40_summary.json").read_text(encoding="utf-8"))

    arm_ey = {k: ey["arms"][k]["gt_45_60"] for k in ey["arms"]}
    s3 = ey["three_seed_stats"]["gt_45_60"]

    fig, axes = plt.subplots(1, 3, figsize=(W_IN, H_IN), dpi=300)
    plt.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.22, wspace=0.36)

    # -------------------------------------------------------------------------
    # Panel (a): Pooled Perceptual Realism (FID_face & FID_full) on Extreme-Yaw-60 (n=60)
    # -------------------------------------------------------------------------
    ax_a = axes[0]
    order_a = [
        ("arm0_frozen_orig", "Orig"),
        ("ablation_no_frontend_step1200", "w/o\nFront."),
        ("musetalk_v15", "Muse-\nTalk"),
        ("wav2lip_256", "Wav2-\nLip"),
        ("pa_lora_v2_3seed", "PA-LoRA\n(Ours)"),
        ("latentsync_v16", "Latent-\nSync*"),
    ]
    xs = np.arange(len(order_a))
    fid_face, fid_face_sd, fid_full, fid_full_sd = [], [], [], []
    for k, _ in order_a:
        if k == "pa_lora_v2_3seed":
            fid_face.append(float(s3["fid_face"]["mean"]))
            fid_face_sd.append(float(s3["fid_face"]["std"]))
            fid_full.append(float(s3["fid_full"]["mean"]))
            fid_full_sd.append(float(s3["fid_full"]["std"]))
        else:
            fid_face.append(float(arm_ey[k]["fid_face"]))
            fid_face_sd.append(0.0)
            fid_full.append(float(arm_ey[k]["fid_full"]))
            fid_full_sd.append(0.0)

    colors_face = ["#4B5563", "#9CA3AF", "#15803D", "#6B7280", "#B91C1C", "#0F766E"]
    colors_full = ["#9CA3AF", "#D1D5DB", "#86EFAC", "#CBD5E1", "#FCA5A5", "#99F6E4"]

    w = 0.37
    b1 = ax_a.bar(xs - w / 2, fid_face, yerr=fid_face_sd, capsize=1.4, error_kw={"lw": 0.6}, width=w, color=colors_face, edgecolor="#1F2937", linewidth=0.45, label=r"$\mathrm{FID}_{\mathrm{face}}\downarrow$")
    b2 = ax_a.bar(xs + w / 2, fid_full, yerr=fid_full_sd, capsize=1.4, error_kw={"lw": 0.6}, width=w, color=colors_full, edgecolor="#374151", linewidth=0.45, hatch="///", label=r"$\mathrm{FID}_{\mathrm{full}}\downarrow$")

    # Subtle separator between single-step real-time methods and 20-step offline LatentSync 1.6
    ax_a.axvline(4.5, color="#0F766E", linestyle=":", linewidth=0.75, alpha=0.8, zorder=1)

    for idx, bar in enumerate(b1):
        val = fid_face[idx]
        is_v2 = order_a[idx][0] == "pa_lora_v2_3seed"
        is_ls = order_a[idx][0] == "latentsync_v16"
        ax_a.text(bar.get_x() + bar.get_width() / 2, val + fid_face_sd[idx] + 0.35, f"{val:.2f}",
                  ha="center", va="bottom", fontsize=4.55, fontweight="bold" if is_v2 else "normal",
                  color="#991B1B" if is_v2 else ("#0F766E" if is_ls else "#111827"))
    for idx, bar in enumerate(b2):
        val = fid_full[idx]
        ax_a.text(bar.get_x() + bar.get_width() / 2 + 0.03, val + fid_full_sd[idx] + 0.30, f"{val:.2f}",
                  ha="center", va="bottom", fontsize=4.25, color="#374151")

    # Note DINet off-scale cleanly without squashing the 6–19 FID comparison band
    dinet_ff = float(arm_ey["dinet_256"]["fid_face"])
    dinet_fu = float(arm_ey["dinet_256"]["fid_full"])
    ax_a.text(
        0.97, 0.72,
        f"DINet (off-scale):\n{dinet_ff:.1f} / {dinet_fu:.1f}\n*20-step diff. (1.5 fps)",
        transform=ax_a.transAxes, ha="right", va="top", fontsize=4.25, color="#4B5563", zorder=7,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.96, edgecolor="#D1D5DB", linewidth=0.45),
    )

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in order_a], fontsize=4.95)
    ax_a.set_ylim(0.0, 23.2)
    ax_a.set_ylabel("FID (lower is better)", fontsize=5.9)
    ax_a.set_title("(a) Realism on Extreme-Yaw-60", fontsize=6.4, fontweight="bold", pad=6)
    ax_a.tick_params(axis="y", labelsize=5.2)
    ax_a.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.45)
    ax_a.legend(loc="upper right", fontsize=4.8, frameon=True, edgecolor="#D1D5DB")

    # -------------------------------------------------------------------------
    # Panel (b): Dual-Anchor Relative Gains (vs. MuseTalk v1.5 AND vs. IPTalker Orig)
    # -------------------------------------------------------------------------
    ax_b = axes[1]
    g_mt = ey["relative_gains_v2_3seed"]["musetalk_v15"]
    g_or = ey["relative_gains_v2_3seed"]["arm0_frozen_orig"]
    sig_mt = ey["significance_vs_v2_s456"]["musetalk_v15"]
    sig_or = ey["significance_vs_v2_s456"]["arm0_frozen_orig"]

    ca_v2 = ca["arms"]["pa_lora_v2_s456"]["all_40"]
    ca_mt = ca["arms"]["musetalk_v15"]["all_40"]
    ca_or = ca["arms"]["arm0_frozen_orig"]["all_40"]
    ca_sig_mt = ca["significance_vs_v2"]["musetalk_v15"]["all_40"]
    ca_sig_or = ca["significance_vs_v2"]["arm0_frozen_orig"]["all_40"]

    rows_b = [
        (r"$\mathrm{FID}_{\mathrm{face}}$ ($\downarrow$)", -g_or["fid_face"], -g_mt["fid_face"], "", ""),
        (r"$\mathrm{FID}_{\mathrm{full}}$ ($\downarrow$)", -g_or["fid_full"], -g_mt["fid_full"], "", ""),
        (r"Lip LMD ($\downarrow$)", -g_or["lip_lmd_norm"], -g_mt["lip_lmd_norm"], sig_stars(sig_or["lip_lmd_norm"]["wilcoxon_p"]), ""),
        (r"Tenengrad ($\uparrow$)", g_or["mouth_tenengrad_ratio"], g_mt["mouth_tenengrad_ratio"], sig_stars(sig_or["mouth_tenengrad_ratio"]["wilcoxon_p"]), sig_stars(sig_mt["mouth_tenengrad_ratio"]["wilcoxon_p"])),
        (r"LSE-C EY60 ($\uparrow$)", g_or["lse_c"], g_mt["lse_c"], sig_stars(sig_or["lse_c"]["wilcoxon_p"]), ""),
        (r"LSE-C CA40 ($\uparrow$)", 100.0 * (ca_v2["lse_c"] - ca_or["lse_c"]) / ca_or["lse_c"], 100.0 * (ca_v2["lse_c"] - ca_mt["lse_c"]) / ca_mt["lse_c"], sig_stars(ca_sig_or["lse_c"]["wilcoxon_p"]), sig_stars(ca_sig_mt["lse_c"]["wilcoxon_p"])),
        (r"CA40 $\mathrm{FID}$ ($\downarrow$)", -100.0 * (ca_v2["fid_face"] - ca_or["fid_face"]) / ca_or["fid_face"], -100.0 * (ca_v2["fid_face"] - ca_mt["fid_face"]) / ca_mt["fid_face"], "", ""),
    ]
    y_pos = np.arange(len(rows_b))[::-1]
    bh = 0.37
    vals_or = [r[1] for r in rows_b]
    vals_mt = [r[2] for r in rows_b]
    ax_b.barh(y_pos + bh / 2, vals_or, height=bh, color="#B91C1C", edgecolor="#7F1D1D", linewidth=0.45, label="vs. IPTalker Orig")
    ax_b.barh(y_pos - bh / 2, vals_mt, height=bh, color="#15803D", edgecolor="#14532D", linewidth=0.45, label="vs. MuseTalk v1.5")
    ax_b.axvline(0.0, color="#374151", linewidth=0.6)

    for yi, (_, vo, vm, so, sm) in zip(y_pos, rows_b):
        ax_b.text(vo + 1.0, yi + bh / 2, f"+{vo:.1f}%{so}", va="center", ha="left", fontsize=4.5, color="#991B1B")
        ax_b.text(vm + 1.0, yi - bh / 2, f"+{vm:.1f}%{sm}", va="center", ha="left", fontsize=4.5, color="#166534")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=5.0)
    ax_b.set_xlim(0.0, 74.0)
    ax_b.set_xlabel("Relative gain of PA-LoRA (%)", fontsize=5.9)
    ax_b.set_title("(b) Dual-Anchor Gains (EY60 & CA40)", fontsize=6.4, fontweight="bold", pad=6)
    ax_b.tick_params(axis="x", labelsize=5.2)
    ax_b.grid(axis="x", linestyle="--", alpha=0.3, linewidth=0.45)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.985, 0.50), fontsize=4.65, frameon=True, edgecolor="#D1D5DB", facecolor="white", framealpha=0.95)

    # -------------------------------------------------------------------------
    # Panel (c): 2D Sync-Realism Pareto Frontier (Single-Step vs. 20-Step Offline Diffusion)
    # -------------------------------------------------------------------------
    ax_c = axes[2]
    pts = [
        ("arm0_frozen_orig", "IPTalker Orig", "#4B5563", "o", (-0.20, 0.19), "right"),
        ("ablation_no_frontend_step1200", "w/o Frontend", "#7C3AED", "P", (0.40, -0.05), "left"),
        ("musetalk_v15", "MuseTalk v1.5", "#15803D", "^", (0.40, 0.15), "left"),
        ("wav2lip_256", "Wav2Lip-256", "#6B7280", "s", (0.50, -0.03), "left"),
        ("pa_lora_v2_3seed", "PA-LoRA\n(Ours, 16.6–26.2 fps)", "#B91C1C", "*", (0.65, 0.08), "left"),
        ("latentsync_v16", "LatentSync 1.6\n(20-step, 1.5 fps, 1.27B)", "#0F766E", "v", (0.55, 0.00), "left"),
    ]
    for k, lbl, col, mk, (dx, dy), ha_lbl in pts:
        if k == "pa_lora_v2_3seed":
            xv, xerr = float(s3["fid_face"]["mean"]), float(s3["fid_face"]["std"])
            yv, yerr = float(s3["lse_c"]["mean"]), float(s3["lse_c"]["std"])
            ax_c.errorbar(xv, yv, xerr=xerr, yerr=yerr, fmt=mk, markersize=8.0, color=col, ecolor=col, elinewidth=0.9, capsize=2.0, markeredgecolor="#111827", markeredgewidth=0.45, zorder=7)
        else:
            xv, yv = float(arm_ey[k]["fid_face"]), float(arm_ey[k]["lse_c"])
            ms = 5.8 if k == "latentsync_v16" else 5.0
            ax_c.plot(xv, yv, marker=mk, markersize=ms, color=col, markeredgecolor="#111827", markeredgewidth=0.4, linestyle="none", zorder=6)
        ax_c.text(
            xv + dx, yv + dy, lbl, fontsize=4.55,
            fontweight="bold" if k in ("pa_lora_v2_3seed", "latentsync_v16") else "normal",
            color=col if k != "wav2lip_256" else "#374151", va="center", ha=ha_lbl, zorder=8,
        )

    # Single-step real-time Pareto frontier line connecting PA-LoRA & Wav2Lip-256
    xv2, yv2 = float(s3["fid_face"]["mean"]), float(s3["lse_c"]["mean"])
    xw, yw = float(arm_ey["wav2lip_256"]["fid_face"]), float(arm_ey["wav2lip_256"]["lse_c"])
    ax_c.plot([xv2, xw], [yv2, yw], linestyle="--", color="#B91C1C", linewidth=0.95, alpha=0.85, zorder=5)
    ax_c.text(10.35, 3.58, "1-step\nPareto", fontsize=4.45, color="#991B1B", style="italic", ha="left")

    # Right-edge arrow note for off-scale DINet
    ax_c.annotate(
        f"DINet ({dinet_ff:.1f}, {arm_ey['dinet_256']['lse_c']:.2f})",
        xy=(20.6, 2.55), xytext=(14.0, 2.55),
        fontsize=4.35, color="#B45309", va="center", ha="left",
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=0.7),
    )

    ax_c.set_xlim(5.2, 20.8)
    ax_c.set_ylim(2.38, 4.68)
    ax_c.set_xlabel(r"Extreme-Yaw-60 $\mathrm{FID}_{\mathrm{face}}$ ($\downarrow$ better)", fontsize=5.9)
    ax_c.set_ylabel(r"External SyncNet LSE-C ($\uparrow$ better)", fontsize=5.9)
    ax_c.set_title("(c) Sync–Realism Frontier (1-Step vs. Diff.)", fontsize=6.2, fontweight="bold", pad=6)
    ax_c.tick_params(axis="both", labelsize=5.2)
    ax_c.grid(True, linestyle="--", alpha=0.3, linewidth=0.45)

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig6_gt45_extended_benchmark.{ext}", dpi=300)
    plt.close(fig)
    print("Generated updated Fig 3 (fig6_gt45_extended_benchmark with DINet & LatentSync 1.6) in", OUT_DIR)


if __name__ == "__main__":
    main()
