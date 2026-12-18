#!/usr/bin/env python3
"""Evaluate Tenengrad, TDR, and internal SyncNet on cross_audio_40 MP4s,
merge with external SyncNet v2 (LSE-C/LSE-D), ArcFace CSIM, and InceptionV3 FID_face/FID_full,
run paired two-sided Wilcoxon tests, and write cross_audio_40_summary.json & Markdown table."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import wilcoxon

EXP26_REPRO = Path(__file__).resolve().parents[2] / "palora"
EXP27_REPRO = Path(__file__).resolve().parents[2] / "palora"
for p in (EXP26_REPRO, EXP27_REPRO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_exp01_full_ablation import MOUTH_LIP_INDEX, SyncNetPerception, tenengrad  # noqa: E402
from eval_internal_metrics import crop_320x416_from_full_rgb, read_mp4_frames_rgb  # noqa: E402

TZ_SH = timezone(timedelta(hours=8))


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def safe_wilcoxon(a_vals: list[float], b_vals: list[float], higher_better: bool) -> dict:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    n = len(a)
    if n < 3:
        return {"n": n, "delta": None, "wilcoxon_p": None, "wins": 0}
    diff = a - b
    wins = int(np.sum(diff > 0)) if higher_better else int(np.sum(diff < 0))
    if np.allclose(diff, 0.0):
        wp = 1.0
    else:
        try:
            wp = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            wp = None
    return {
        "n": n,
        "mean_v2": round(float(np.mean(a)), 5),
        "mean_ref": round(float(np.mean(b)), 5),
        "delta": round(float(np.mean(diff)), 5),
        "wilcoxon_p": round(wp, 6) if wp is not None else None,
        "wins": wins,
    }


def eval_extra_for_arm(arm: str, entries: list[dict], ca_dir: Path, sync_net: SyncNetPerception) -> dict:
    cache_p = ca_dir / "results/eval_cache" / f"ca_extra_{arm}.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))

    rows = []
    for ent in entries:
        cid = ent["clip_id"]
        cdir = Path(ent["clip_dir"])
        usable_t = int(ent["usable_t"])
        with np.load(cdir / "meta.npz") as m:
            lms_crop = m["lms_crop"][:usable_t].copy()
            crop_boxes = m["crop_boxes"][:usable_t].copy()
            pad = int(m["pad"])
        ds = np.load(Path(ent["ds_npy_path"]))[:usable_t]
        mp4_p = ca_dir / "videos" / arm / f"{cid}.mp4"
        gen_full = read_mp4_frames_rgb(mp4_p, usable_t)
        gt_crops = [cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB) for t in range(usable_t)]
        gen_crops = [crop_320x416_from_full_rgb(gen_full[t], crop_boxes[t], pad) for t in range(usable_t)]

        ten_ratios, gn_diffs, gt_diffs = [], [], []
        prev_gn, prev_gt = None, None
        for t in range(usable_t):
            pts = lms_crop[t, MOUTH_LIP_INDEX]
            x0 = max(0, int(math.floor(np.min(pts[:, 0]))) - 20)
            x1 = min(320, int(math.ceil(np.max(pts[:, 0]))) + 20)
            y0 = max(0, int(math.floor(np.min(pts[:, 1]))) - 20)
            y1 = min(416, int(math.ceil(np.max(pts[:, 1]))) + 20)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            gt_m, gn_m = gt_crops[t][y0:y1, x0:x1], gen_crops[t][y0:y1, x0:x1]
            t_gt = tenengrad(cv2.cvtColor(gt_m, cv2.COLOR_RGB2GRAY))
            if t_gt > 1e-6:
                ten_ratios.append(tenengrad(cv2.cvtColor(gn_m, cv2.COLOR_RGB2GRAY)) / t_gt)
            if prev_gn is not None and prev_gn.shape == gn_m.shape:
                gn_diffs.append(float(np.mean(np.abs(gn_m.astype(np.float64) - prev_gn.astype(np.float64)))))
                gt_diffs.append(float(np.mean(np.abs(gt_m.astype(np.float64) - prev_gt.astype(np.float64)))))
            prev_gn, prev_gt = gn_m, gt_m

        sync_scores = []
        win_starts = list(range(0, usable_t - 8, 5))
        if win_starts:
            with torch.no_grad():
                clips_b = np.stack([
                    np.stack([gen_crops[k][128:384, 32:288, :].astype(np.float32) / 255.0 for k in range(s + 2, s + 7)], axis=0)
                    for s in win_starts
                ], axis=0)
                ds_b = np.stack([ds[s:s + 9] for s in win_starts], axis=0)
                for b0 in range(0, len(win_starts), 16):
                    ct = torch.from_numpy(clips_b[b0:b0 + 16]).permute(0, 1, 4, 2, 3).reshape(-1, 15, 256, 256).float().cuda()
                    dt = torch.from_numpy(ds_b[b0:b0 + 16]).permute(0, 2, 1).float().cuda()
                    for sc in sync_net(ct, dt).view(-1).cpu().numpy():
                        if math.isfinite(float(sc)):
                            sync_scores.append(float(sc))

        rows.append({
            "clip_id": cid,
            "bucket": ent["angle_bucket_p90"],
            "mouth_tenengrad_ratio": round(float(np.median(ten_ratios)), 5) if ten_ratios else None,
            "mouth_temp_diff_ratio": round(float(np.mean(gn_diffs) / max(1e-6, np.mean(gt_diffs))), 5) if gt_diffs else None,
            "syncnet_score": round(float(np.mean(sync_scores)), 5) if sync_scores else None,
        })

    out = {"arm": arm, "per_clip": rows}
    cache_p.parent.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ca-dir", type=Path, default=Path("runs/EXP-20261216-01/cross_audio"))
    parser.add_argument("--syncnet-ckpt", type=Path, default=Path("weights/syncnet_256mouth.pth"))
    parser.add_argument("--arms", nargs="+", default=[
        "arm0_frozen_orig", "wav2lip_256", "musetalk_v15",
        "pa_lora_full_step1200", "pa_lora_v2_s456", "S3_wo_audio_freeze",
    ])
    args = parser.parse_args()

    man = json.loads((args.ca_dir / "cross_audio_40_as_test_manifest.json").read_text(encoding="utf-8"))
    entries = man["test_ok"]
    sync_net = SyncNetPerception(str(args.syncnet_ckpt)).cuda().eval()

    extra_by_arm = {}
    ext_by_arm = {}
    for arm in args.arms:
        extra_by_arm[arm] = eval_extra_for_arm(arm, entries, args.ca_dir, sync_net)
        ext_p = args.ca_dir / "results/eval_cache" / f"external_{arm}.json"
        if ext_p.exists():
            ext_by_arm[arm] = json.loads(ext_p.read_text(encoding="utf-8"))
    del sync_net
    gc.collect()
    torch.cuda.empty_cache()

    def agg_arm(arm: str, bucket_filter: str | None) -> dict:
        erows = [r for r in extra_by_arm[arm]["per_clip"] if bucket_filter is None or r["bucket"] == bucket_filter]
        ext_d = ext_by_arm.get(arm, {})
        ext_block = ext_d.get("overall_celebvhq") if bucket_filter is None else ext_d.get("by_bucket", {}).get(bucket_filter, {})
        out = {"n": len(erows)}
        for k in ("lse_c", "lse_d", "csim", "fid_face", "fid_full"):
            out[k] = ext_block.get(k) if ext_block else None
        for k in ("syncnet_score", "mouth_tenengrad_ratio", "mouth_temp_diff_ratio"):
            vals = [r[k] for r in erows if r.get(k) is not None and math.isfinite(r[k])]
            out[k] = round(float(np.mean(vals)), 5) if vals else None
        return out

    summary = {"generated_at": now_iso(), "arms": {}, "significance_vs_v2": {}}
    for arm in args.arms:
        summary["arms"][arm] = {
            "all_40": agg_arm(arm, None),
            "gt_45_24": agg_arm(arm, "gt_45"),
            "30_45_16": agg_arm(arm, "30_45"),
        }

    # Paired Wilcoxon tests: pa_lora_v2_s456 vs every other arm on all_40 & gt_45_24
    primary = "pa_lora_v2_s456"
    if primary in ext_by_arm:
        for ref in [a for a in args.arms if a != primary and a in ext_by_arm]:
            summary["significance_vs_v2"][ref] = {}
            for btag, bfilt in (("all_40", None), ("gt_45_24", "gt_45")):
                p_ext = {r["clip_id"]: r for r in ext_by_arm[primary]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                r_ext = {r["clip_id"]: r for r in ext_by_arm[ref]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                p_ex = {r["clip_id"]: r for r in extra_by_arm[primary]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                r_ex = {r["clip_id"]: r for r in extra_by_arm[ref]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                tests = {}
                for mk, hb, src in (
                    ("lse_c", True, "ext"), ("lse_d", False, "ext"), ("csim", True, "ext"),
                    ("syncnet_score", True, "ex"), ("mouth_tenengrad_ratio", True, "ex"),
                ):
                    pm, rm = (p_ext, r_ext) if src == "ext" else (p_ex, r_ex)
                    xs, ys = [], []
                    for cid in sorted(pm):
                        va, vb = pm[cid].get(mk), rm.get(cid, {}).get(mk)
                        if va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb):
                            xs.append(float(va))
                            ys.append(float(vb))
                    tests[mk] = safe_wilcoxon(xs, ys, hb)
                summary["significance_vs_v2"][ref][btag] = tests

    out_root = args.ca_dir.parent / "results"
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "cross_audio_40_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# Cross-Audio Dubbing Benchmark (`cross_audio_40.json`, `n=40`: `24 gt_45` + `16 30_45`)\n"]
    for btag, title in (("all_40", "All 40 Cross-Audio Pairs"), ("gt_45_24", "Extreme-Yaw `>45°` Subset (`n=24`)"), ("30_45_16", "`30°–45°` Subset (`n=16`)")):
        md.append(f"## {title}\n")
        md.append("| Arm | n | LSE-C ↑ | LSE-D ↓ | CSIM ↑ | FID_face ↓ | FID_full ↓ | SyncNet ↑ | Tenengrad ↑ | TDR |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in args.arms:
            d = summary["arms"][arm][btag]
            md.append(f"| `{arm}` | {d['n']} | {d['lse_c']} | {d['lse_d']} | {d['csim']} | {d['fid_face']} | {d['fid_full']} | {d['syncnet_score']} | {d['mouth_tenengrad_ratio']} | {d['mouth_temp_diff_ratio']} |")
        md.append("")
    (out_root / "cross_audio_40_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
