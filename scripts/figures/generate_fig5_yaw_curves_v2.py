#!/usr/bin/env python3
"""Generate publication-quality Fig. 2 (fig5_yaw_degradation_curves):
Pose-stratified curves across HDTF-Holdout, <=15°, 15-30°, 30-45°, and Extreme-Yaw-60 (>45°)
showing PA-LoRA (3-seed mean +/- std) vs IPTalker Orig, DINet, MuseTalk v1.5, Wav2Lip-256,
w/o Gate, and offline 20-step LatentSync 1.6 (EXP-20261218-01 + EXP-20261216-01)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

W_IN = 183.0 / 25.4
H_IN = 68.0 / 25.4

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "assets"


def get_series(t200: dict, ey60: dict, arm: str, metric: str) -> tuple[list[float], list[float]]:
    buckets = ("hdtf_holdout", "le_15", "15_30", "30_45", "ey60")
    if arm == "pa_lora_v2_3seed":
        means, stds = [], []
        for b in buckets:
            src = ey60["three_seed_stats"]["gt_45_60"] if b == "ey60" else t200["three_seed_stats"][b]
            means.append(float(src[metric]["mean"]))
            stds.append(float(src[metric]["std"]))
        return means, stds
    vals = []
    for b in buckets:
        src = ey60["arms"][arm]["gt_45_60"] if b == "ey60" else t200["arms"][arm][b]
        vals.append(float(src[metric]))
    return vals, [0.0] * len(vals)


def main() -> None:
    t200 = json.loads((DATA_DIR / "p2_test200_summary.json").read_text(encoding="utf-8"))
    ey60 = json.loads((DATA_DIR / "p2_extreme_yaw_60_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(W_IN, H_IN), dpi=300)
    plt.subplots_adjust(left=0.065, right=0.985, top=0.73, bottom=0.20, wspace=0.31)

    xs = np.arange(5)
    x_labels = ["HDTF\nHoldout", r"$\leq 15^\circ$", r"$15^\circ$–$30^\circ$", r"$30^\circ$–$45^\circ$", r"$>45^\circ$" + "\n(n=60)"]

    curves = [
        ("arm0_frozen_orig", "IPTalker Orig", "#4B5563", "o", "--", 1.10),
        ("dinet_256", "DINet (AAAI'23)", "#D97706", "D", ":", 1.10),
        ("musetalk_v15", "MuseTalk v1.5", "#15803D", "^", "-.", 1.10),
        ("wav2lip_256", "Wav2Lip-256", "#6B7280", "s", ":", 1.10),
        ("ablation_no_gate_step1200", "w/o Gate (g≡1)", "#2563EB", "x", "--", 1.00),
        ("latentsync_v16", "LatentSync 1.6 (20-step, 1.5 fps)", "#0F766E", "v", (0, (4, 1.5, 1, 1.5)), 1.15),
        ("pa_lora_v2_3seed", "PA-LoRA (Ours, 3-seed)", "#B91C1C", "*", "-", 1.65),
    ]

    panels = [
        (axes[0], "lip_lmd_norm", r"Normalized Lip LMD ($\downarrow$)", "(a) Lip Landmark Error", (0.0038, 0.024), False),
        (axes[1], "csim", r"ArcFace CSIM ($\uparrow$)", "(b) Identity Similarity", (0.65, 1.00), False),
        (axes[2], "fid_face", r"$\mathrm{FID}_{\mathrm{face}}$ ($\downarrow$, log scale)", "(c) Perceptual Face FID", (3.8, 76.0), True),
    ]

    handles, labels = [], []
    for p_idx, (ax, metric, ylabel, title, ylim, use_log) in enumerate(panels):
        for arm, lbl, col, mk, ls, lw in curves:
            ys, es = get_series(t200, ey60, arm, metric)
            ms = 6.2 if mk == "*" else 3.6
            ln = ax.plot(
                xs, ys, marker=mk, linestyle=ls, color=col, linewidth=lw, markersize=ms,
                label=lbl, zorder=6 if "v2" in arm else (5 if "latentsync" in arm else 3),
            )[0]
            if arm == "pa_lora_v2_3seed":
                y_arr, e_arr = np.asarray(ys), np.asarray(es)
                ax.fill_between(xs, y_arr - e_arr, y_arr + e_arr, color=col, alpha=0.18, zorder=4)
            if p_idx == 0:
                handles.append(ln)
                labels.append(lbl)
        ax.axvline(0.5, color="#9CA3AF", linestyle=":", linewidth=0.8)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=5.3)
        if use_log:
            ax.set_yscale("log")
            ax.set_yticks([5, 10, 20, 40, 65])
            ax.yaxis.set_major_formatter(mticker.ScalarFormatter())
            ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel, fontsize=5.9)
        ax.set_title(title, fontsize=6.4, fontweight="bold", pad=5)
        ax.tick_params(axis="y", labelsize=5.2)
        ax.grid(True, linestyle="--", alpha=0.3, linewidth=0.45)

    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
        ncol=4, fontsize=5.15, frameon=True, edgecolor="#D1D5DB",
        columnspacing=1.0, handlelength=1.8, handletextpad=0.45,
    )

    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"fig5_yaw_degradation_curves.{ext}", dpi=300)
    plt.close(fig)
    print("Generated updated Fig 2 (fig5_yaw_degradation_curves with DINet & LatentSync 1.6) in", OUT_DIR)


if __name__ == "__main__":
    main()
