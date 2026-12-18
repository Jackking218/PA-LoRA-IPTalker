#!/usr/bin/env python3
"""Unified P2 Master Aggregator (EXP-20261218-01):
Combines sealed EXP-20261216-01 baselines with newly evaluated P2 arms (dinet_256, latentsync_v16)
under identical metrics, exact pooled Extreme-Yaw-60 InceptionV3 FID, and paired two-sided Wilcoxon tests.
Does NOT modify any file inside EXP-20261216-01.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3
from scipy.stats import ttest_rel, wilcoxon

EXP27_REPRO = Path(__file__).resolve().parents[2] / "palora"
if str(EXP27_REPRO) not in sys.path:
    sys.path.insert(0, str(EXP27_REPRO))

from eval_external_metrics import (  # noqa: E402
    crop_face_square_rgb,
    extract_inception_feats,
    read_clip_frames_bgr,
)

TZ_SH = timezone(timedelta(hours=8))
MAN27 = Path("data/test_manifest_v1.json")
MAN28 = Path("manifests/gt45_ext_manifest_v1.json")
STRATA_P = Path("manifests/eval_strata_tags_v2.json")

STAGE4_ARMS = (
    "arm0_frozen_orig",
    "wav2lip_256",
    "musetalk_v15",
    "pa_lora_full_step1200",
    "ablation_no_frontend_step1200",
    "ablation_no_gate_step1200",
    "pa_lora_v2_s456",
    "pa_lora_v2_s1024",
    "pa_lora_v2_s2026",
)
V2_SEEDS = ("pa_lora_v2_s456", "pa_lora_v2_s1024", "pa_lora_v2_s2026")
P2_ARMS = ("dinet_256", "latentsync_v16")

METRICS = (
    "mouth_open_mae", "lip_lmd_norm", "mouth_open_pearson_r", "mouth_vel_pearson_r",
    "mouth_tenengrad_ratio", "mouth_ssim", "mouth_psnr", "mouth_l1",
    "mouth_temp_diff_ratio", "syncnet_score", "lse_c", "lse_d", "csim",
)
SIG_SPEC = (
    ("mouth_open_mae", False), ("lip_lmd_norm", False), ("mouth_open_pearson_r", True),
    ("mouth_vel_pearson_r", True), ("mouth_tenengrad_ratio", True), ("mouth_ssim", True),
    ("mouth_psnr", True), ("mouth_l1", False), ("syncnet_score", True),
    ("lse_c", True), ("lse_d", False), ("csim", True),
)


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def load_entries(man_path: Path) -> list[dict]:
    man = json.loads(man_path.read_text(encoding="utf-8"))
    out = []
    for item in man["test_ok"]:
        cdir = Path(item["clip_dir"])
        with np.load(cdir / "meta.npz") as m:
            ds_len = int(np.load(Path(item["ds_npy_path"])).shape[0])
            ut = min(int(m["lms_crop"].shape[0]), ds_len, int(m["yaws"].shape[0]))
        if ut < 12:
            continue
        ent = dict(item)
        ent["usable_t"] = ut
        out.append(ent)
    return out


def merge_arm_per_clip(sub_dir: Path, arm: str) -> dict | None:
    ec = sub_dir / "results/eval_cache"
    p_int = ec / f"internal_{arm}.json"
    p_ext = ec / f"external_{arm}.json"
    p_b1 = ec / f"b1_{arm}.json"
    if not (p_int.exists() and p_ext.exists() and p_b1.exists()):
        return None
    d_int = json.loads(p_int.read_text(encoding="utf-8"))
    d_ext = json.loads(p_ext.read_text(encoding="utf-8"))
    d_b1 = json.loads(p_b1.read_text(encoding="utf-8"))
    m_int = {r["clip_id"]: r for r in d_int["per_clip"]}
    m_ext = {r["clip_id"]: r for r in d_ext["per_clip"]}
    m_b1 = {r["clip_id"]: r for r in d_b1["per_clip"]}
    merged = {}
    for cid in m_int:
        row = dict(m_int[cid])
        if cid in m_ext:
            row.update({k: v for k, v in m_ext[cid].items() if k not in ("clip_id", "bucket", "source")})
        if cid in m_b1:
            row.update({k: v for k, v in m_b1[cid].items() if k not in ("clip_id", "bucket", "source")})
        merged[cid] = row
    return {"per_clip": merged, "ext_raw": d_ext}


def agg_rows(rows: list[dict], fid_face: float | None = None, fid_full: float | None = None) -> dict:
    out = {"n": len(rows)}
    for k in METRICS:
        vals = [float(r[k]) for r in rows if r.get(k) is not None and math.isfinite(float(r[k]))]
        out[k] = round(float(np.mean(vals)), 5) if vals else None
    out["fid_face"] = round(float(fid_face), 4) if fid_face is not None else None
    out["fid_full"] = round(float(fid_full), 4) if fid_full is not None else None
    return out


def safe_paired(a_vals: list[float], b_vals: list[float], higher_better: bool) -> dict:
    a, b = np.asarray(a_vals, dtype=np.float64), np.asarray(b_vals, dtype=np.float64)
    n = len(a)
    if n < 3:
        return {"n": n, "delta": None, "wilcoxon_p": None, "ttest_p": None, "wins": 0}
    diff = a - b
    wins = int(np.sum(diff > 0)) if higher_better else int(np.sum(diff < 0))
    if np.allclose(diff, 0.0):
        wp, tp = 1.0, 1.0
    else:
        try:
            wp = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            wp = None
        try:
            tp = float(ttest_rel(a, b).pvalue)
        except Exception:
            tp = None
    return {
        "n": n,
        "mean_pa": round(float(np.mean(a)), 5),
        "mean_ref": round(float(np.mean(b)), 5),
        "delta": round(float(np.mean(diff)), 5),
        "wilcoxon_p": round(wp, 6) if wp is not None else None,
        "ttest_p": round(tp, 6) if tp is not None else None,
        "wins": wins,
    }


def pct_change(val: float | None, ref: float | None) -> float | None:
    if val is None or ref is None or abs(ref) < 1e-12:
        return None
    return round(100.0 * (val - ref) / ref, 2)


def compute_fid_pair(gt_feats: np.ndarray, gn_feats: np.ndarray) -> float:
    mu1, sig1 = np.mean(gt_feats, axis=0), np.cov(gt_feats, rowvar=False)
    mu2, sig2 = np.mean(gn_feats, axis=0), np.cov(gn_feats, rowvar=False)
    return float(calculate_frechet_distance(mu1, sig1, mu2, sig2))


def compute_pooled_gt45_60_fids(
    exp4: Path, exp_p2: Path, p2_arms: list[str], ent_12: list[dict], ent_48: list[dict]
) -> dict[str, dict]:
    base_cache_p = exp4 / "results/pooled_gt45_60_fid_cache.json"
    p2_cache_p = exp_p2 / "results/pooled_gt45_60_fid_cache_p2.json"
    cached = json.loads(base_cache_p.read_text(encoding="utf-8")) if base_cache_p.exists() else {}
    if p2_cache_p.exists():
        cached.update(json.loads(p2_cache_p.read_text(encoding="utf-8")))

    needed = [a for a in p2_arms if a not in cached]
    if not needed:
        p2_cache_p.parent.mkdir(parents=True, exist_ok=True)
        p2_cache_p.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
        return cached

    device = "cuda" if torch.cuda.is_available() else "cpu"
    inc_model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    all_60 = [(e, "test200") for e in ent_12] + [(e, "gt45_ext") for e in ent_48]
    gt_face_list, gt_full_list = [], []
    meta_cache = {}
    for ent, split_tag in all_60:
        cid = ent["clip_id"]
        cdir = Path(ent["clip_dir"])
        ut = ent["usable_t"]
        with np.load(cdir / "meta.npz") as m:
            crop_boxes = m["crop_boxes"][:ut].copy()
            pad = int(m["pad"])
        meta_cache[cid] = (crop_boxes, pad, ut)
        frames = read_clip_frames_bgr(ent, vid_dir=None)
        fidx = list(range(0, ut, 2))
        gt_face_list.append(extract_inception_feats(inc_model, [crop_face_square_rgb(frames[t], crop_boxes[t], pad, 256) for t in fidx], device=device, batch_size=64))
        gt_full_list.append(extract_inception_feats(inc_model, [cv2.resize(cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB), (299, 299), interpolation=cv2.INTER_AREA) for t in fidx], device=device, batch_size=64))
    gt_face_arr = np.concatenate(gt_face_list, axis=0)
    gt_full_arr = np.concatenate(gt_full_list, axis=0)

    for arm in needed:
        gn_face_list, gn_full_list = [], []
        for ent, split_tag in all_60:
            cid = ent["clip_id"]
            crop_boxes, pad, ut = meta_cache[cid]
            vid_dir = exp_p2 / split_tag / "videos" / arm
            frames = read_clip_frames_bgr(ent, vid_dir=vid_dir)
            fidx = list(range(0, ut, 2))
            gn_face_list.append(extract_inception_feats(inc_model, [crop_face_square_rgb(frames[t], crop_boxes[t], pad, 256) for t in fidx], device=device, batch_size=64))
            gn_full_list.append(extract_inception_feats(inc_model, [cv2.resize(cv2.cvtColor(frames[t], cv2.COLOR_BGR2RGB), (299, 299), interpolation=cv2.INTER_AREA) for t in fidx], device=device, batch_size=64))
        gn_face_arr = np.concatenate(gn_face_list, axis=0)
        gn_full_arr = np.concatenate(gn_full_list, axis=0)
        cached[arm] = {
            "fid_face": round(compute_fid_pair(gt_face_arr, gn_face_arr), 4),
            "fid_full": round(compute_fid_pair(gt_full_arr, gn_full_arr), 4),
            "fid_n_frames": int(gn_face_arr.shape[0]),
        }
        print(f"[{now_iso()}] Pooled Extreme-Yaw-60 FID [{arm}]: face={cached[arm]['fid_face']} full={cached[arm]['fid_full']}", flush=True)

    del inc_model
    torch.cuda.empty_cache()
    p2_cache_p.parent.mkdir(parents=True, exist_ok=True)
    p2_cache_p.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
    return cached


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp4-dir", type=Path, default=Path("runs/EXP-20261216-01"))
    parser.add_argument("--exp-p2-dir", type=Path, default=Path("runs/EXP-20261218-01"))
    args = parser.parse_args()

    exp4, exp_p2 = args.exp4_dir, args.exp_p2_dir
    ent200 = load_entries(MAN27)
    ent48 = load_entries(MAN28)
    ent12 = [e for e in ent200 if e["angle_bucket_p90"] == "gt_45"]
    tags = json.loads(STRATA_P.read_text(encoding="utf-8"))["tags_by_clip"]

    t200_data, g48_data = {}, {}
    avail_t200, avail_ey60 = [], []
    for arm in STAGE4_ARMS:
        d200 = merge_arm_per_clip(exp4 / "test200", arm)
        d48 = merge_arm_per_clip(exp4 / "gt45_ext", arm)
        if d200 is not None:
            t200_data[arm] = d200
            avail_t200.append(arm)
        if d200 is not None and d48 is not None:
            g48_data[arm] = d48
            avail_ey60.append(arm)

    p2_ready_ey60 = []
    for arm in P2_ARMS:
        d200 = merge_arm_per_clip(exp_p2 / "test200", arm)
        d48 = merge_arm_per_clip(exp_p2 / "gt45_ext", arm)
        if d200 is not None:
            t200_data[arm] = d200
            avail_t200.append(arm)
        if d200 is not None and d48 is not None:
            g48_data[arm] = d48
            avail_ey60.append(arm)
            p2_ready_ey60.append(arm)

    print(f"[{now_iso()}] test200 arms ({len(avail_t200)}): {avail_t200}", flush=True)
    print(f"[{now_iso()}] ey60 arms ({len(avail_ey60)}): {avail_ey60}", flush=True)

    bucket_preds = {
        "gt_45": lambda r: r["bucket"] == "gt_45",
        "30_45": lambda r: r["bucket"] == "30_45",
        "15_30": lambda r: r["bucket"] == "15_30",
        "le_15": lambda r: r["bucket"] == "le_15",
        "overall_celebvhq": lambda r: r["source"] == "celebvhq",
        "hdtf_val_ref": lambda r: r["bucket"] == "hdtf_val_ref",
        "hdtf_holdout": lambda r: r["bucket"] == "hdtf_holdout",
        "hdtf_all": lambda r: r["source"] == "hdtf",
        "diag_active_speech": lambda r: r["source"] == "celebvhq" and bool(tags.get(r["clip_id"], {}).get("active_speech")),
        "diag_low_light": lambda r: r["source"] == "celebvhq" and bool(tags.get(r["clip_id"], {}).get("low_light")),
        "diag_dynamic_turn": lambda r: r["source"] == "celebvhq" and bool(tags.get(r["clip_id"], {}).get("dynamic_turn")),
        "diag_cross_zero_swing": lambda r: r["source"] == "celebvhq" and bool(tags.get(r["clip_id"], {}).get("cross_zero_swing")),
    }

    t200_summary = {"generated_at": now_iso(), "arms": {}, "three_seed_stats": {}, "significance_vs_v2_s456": {}}
    for arm in avail_t200:
        rows_all = list(t200_data[arm]["per_clip"].values())
        ext_raw = t200_data[arm]["ext_raw"]
        arm_out = {}
        for bk, pred in bucket_preds.items():
            sub = [r for r in rows_all if pred(r)]
            ff = fl = None
            if bk == "overall_celebvhq" and ext_raw.get("overall_celebvhq"):
                ff, fl = ext_raw["overall_celebvhq"].get("fid_face"), ext_raw["overall_celebvhq"].get("fid_full")
            elif bk in ext_raw.get("by_bucket", {}):
                ff, fl = ext_raw["by_bucket"][bk].get("fid_face"), ext_raw["by_bucket"][bk].get("fid_full")
            arm_out[bk] = agg_rows(sub, ff, fl)
        t200_summary["arms"][arm] = arm_out

    if all(s in t200_summary["arms"] for s in V2_SEEDS):
        for bk in bucket_preds:
            st = {}
            for k in (*METRICS, "fid_face", "fid_full"):
                vals = [t200_summary["arms"][s][bk][k] for s in V2_SEEDS if t200_summary["arms"][s][bk].get(k) is not None]
                if vals:
                    st[k] = {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals, ddof=1)), 5)}
            t200_summary["three_seed_stats"][bk] = st

    # Paired Wilcoxon on key test200 buckets (30_45, overall_celebvhq, hdtf_holdout, hdtf_all)
    if "pa_lora_v2_s456" in t200_data:
        for ref in [a for a in P2_ARMS if a in t200_data]:
            t200_summary["significance_vs_v2_s456"][ref] = {}
            for bk in ("overall_celebvhq", "30_45", "15_30", "le_15", "hdtf_holdout", "hdtf_all"):
                pred = bucket_preds[bk]
                p_map = {r["clip_id"]: r for r in t200_data["pa_lora_v2_s456"]["per_clip"].values() if pred(r)}
                r_map = {r["clip_id"]: r for r in t200_data[ref]["per_clip"].values() if pred(r)}
                tests = {}
                for mk, hb in SIG_SPEC:
                    xs, ys = [], []
                    for cid in sorted(set(p_map) & set(r_map)):
                        va, vb = p_map[cid].get(mk), r_map[cid].get(mk)
                        if va is not None and vb is not None and math.isfinite(float(va)) and math.isfinite(float(vb)):
                            xs.append(float(va))
                            ys.append(float(vb))
                    tests[mk] = safe_paired(xs, ys, hb)
                t200_summary["significance_vs_v2_s456"][ref][bk] = tests

    # Pooled Extreme-Yaw-60
    pooled_fids = compute_pooled_gt45_60_fids(exp4, exp_p2, p2_ready_ey60, ent12, ent48)
    ey60 = {
        "generated_at": now_iso(),
        "arms": {},
        "three_seed_stats": {},
        "relative_gains_v2_3seed": {},
        "significance_vs_v2_s456": {},
    }
    ey60_rows_by_arm = {}
    for arm in avail_ey60:
        r12 = [r for r in t200_data[arm]["per_clip"].values() if r["bucket"] == "gt_45"]
        r48 = list(g48_data[arm]["per_clip"].values())
        r60 = r12 + r48
        ey60_rows_by_arm[arm] = {r["clip_id"]: r for r in r60}
        pf = pooled_fids.get(arm, {})
        ey60["arms"][arm] = {
            "gt_45_60": agg_rows(r60, pf.get("fid_face"), pf.get("fid_full")),
            "active_speech": agg_rows([r for r in r60 if bool(tags.get(r["clip_id"], {}).get("active_speech"))]),
            "low_light": agg_rows([r for r in r60 if bool(tags.get(r["clip_id"], {}).get("low_light"))]),
            "dynamic_turn": agg_rows([r for r in r60 if bool(tags.get(r["clip_id"], {}).get("dynamic_turn"))]),
            "cross_zero_swing": agg_rows([r for r in r60 if bool(tags.get(r["clip_id"], {}).get("cross_zero_swing"))]),
        }

    if all(s in ey60["arms"] for s in V2_SEEDS):
        for subk in ("gt_45_60", "active_speech", "low_light", "dynamic_turn", "cross_zero_swing"):
            st = {}
            for k in (*METRICS, "fid_face", "fid_full"):
                vals = [ey60["arms"][s][subk][k] for s in V2_SEEDS if ey60["arms"][s][subk].get(k) is not None]
                if vals:
                    st[k] = {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals, ddof=1)), 5)}
            ey60["three_seed_stats"][subk] = st

        v2m = ey60["three_seed_stats"]["gt_45_60"]
        for anchor in ("arm0_frozen_orig", "dinet_256", "musetalk_v15", "latentsync_v16", "wav2lip_256"):
            if anchor not in ey60["arms"]:
                continue
            ref = ey60["arms"][anchor]["gt_45_60"]
            ey60["relative_gains_v2_3seed"][anchor] = {
                k: pct_change(v2m.get(k, {}).get("mean"), ref.get(k))
                for k in ("fid_face", "fid_full", "mouth_open_mae", "lip_lmd_norm", "mouth_l1", "csim", "lse_c", "mouth_tenengrad_ratio", "mouth_open_pearson_r", "mouth_vel_pearson_r")
            }

    if "pa_lora_v2_s456" in ey60_rows_by_arm:
        p_map = ey60_rows_by_arm["pa_lora_v2_s456"]
        for ref in ("arm0_frozen_orig", "dinet_256", "musetalk_v15", "latentsync_v16", "wav2lip_256"):
            if ref not in ey60_rows_by_arm:
                continue
            r_map = ey60_rows_by_arm[ref]
            ey60["significance_vs_v2_s456"][ref] = {}
            for mk, hb in SIG_SPEC:
                xs, ys = [], []
                for cid in sorted(set(p_map) & set(r_map)):
                    va, vb = p_map[cid].get(mk), r_map[cid].get(mk)
                    if va is not None and vb is not None and math.isfinite(float(va)) and math.isfinite(float(vb)):
                        xs.append(float(va))
                        ys.append(float(vb))
                ey60["significance_vs_v2_s456"][ref][mk] = safe_paired(xs, ys, hb)

    # Cross-Audio-40 combined summary
    ca_summary = {"generated_at": now_iso(), "arms": {}, "significance_vs_v2": {}}
    ca_ext_by_arm, ca_extra_by_arm = {}, {}
    for arm, root in [
        ("arm0_frozen_orig", exp4), ("wav2lip_256", exp4), ("musetalk_v15", exp4),
        ("pa_lora_full_step1200", exp4), ("pa_lora_v2_s456", exp4),
        ("dinet_256", exp_p2), ("latentsync_v16", exp_p2),
    ]:
        ep = root / "cross_audio/results/eval_cache" / f"external_{arm}.json"
        xp = root / "cross_audio/results/eval_cache" / f"ca_extra_{arm}.json"
        if ep.exists() and xp.exists():
            ca_ext_by_arm[arm] = json.loads(ep.read_text(encoding="utf-8"))
            ca_extra_by_arm[arm] = json.loads(xp.read_text(encoding="utf-8"))

    for arm in ca_ext_by_arm:
        ca_summary["arms"][arm] = {}
        for btag, bfilt in (("all_40", None), ("gt_45_24", "gt_45"), ("30_45_16", "30_45")):
            erows = [r for r in ca_extra_by_arm[arm]["per_clip"] if bfilt is None or r["bucket"] == bfilt]
            ext_d = ca_ext_by_arm[arm]
            ext_blk = ext_d.get("overall_celebvhq") if bfilt is None else ext_d.get("by_bucket", {}).get(bfilt, {})
            out = {"n": len(erows)}
            for k in ("lse_c", "lse_d", "csim", "fid_face", "fid_full"):
                out[k] = ext_blk.get(k) if ext_blk else None
            for k in ("syncnet_score", "mouth_tenengrad_ratio", "mouth_temp_diff_ratio"):
                vals = [r[k] for r in erows if r.get(k) is not None and math.isfinite(r[k])]
                out[k] = round(float(np.mean(vals)), 5) if vals else None
            ca_summary["arms"][arm][btag] = out

    if "pa_lora_v2_s456" in ca_ext_by_arm:
        for ref in [a for a in ca_ext_by_arm if a != "pa_lora_v2_s456"]:
            ca_summary["significance_vs_v2"][ref] = {}
            for btag, bfilt in (("all_40", None), ("gt_45_24", "gt_45")):
                p_ext = {r["clip_id"]: r for r in ca_ext_by_arm["pa_lora_v2_s456"]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                r_ext = {r["clip_id"]: r for r in ca_ext_by_arm[ref]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                p_ex = {r["clip_id"]: r for r in ca_extra_by_arm["pa_lora_v2_s456"]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                r_ex = {r["clip_id"]: r for r in ca_extra_by_arm[ref]["per_clip"] if bfilt is None or r["bucket"] == bfilt}
                tests = {}
                for mk, hb, src in (
                    ("lse_c", True, "ext"), ("lse_d", False, "ext"), ("csim", True, "ext"),
                    ("syncnet_score", True, "ex"), ("mouth_tenengrad_ratio", True, "ex"),
                ):
                    pm, rm = (p_ext, r_ext) if src == "ext" else (p_ex, r_ex)
                    xs, ys = [], []
                    for cid in sorted(set(pm) & set(rm)):
                        va, vb = pm[cid].get(mk), rm[cid].get(mk)
                        if va is not None and vb is not None and math.isfinite(va) and math.isfinite(vb):
                            xs.append(float(va))
                            ys.append(float(vb))
                    tests[mk] = safe_paired(xs, ys, hb)
                ca_summary["significance_vs_v2"][ref][btag] = tests

    out_dir = exp_p2 / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "p2_test200_summary.json").write_text(json.dumps(t200_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "p2_extreme_yaw_60_summary.json").write_text(json.dumps(ey60, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "p2_cross_audio_40_summary.json").write_text(json.dumps(ca_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown publication summary
    md = ["# EXP-20261218-01 P2 Master Evaluation Tables (with DINet & LatentSync 1.6)\n"]
    md.append("## 1. Unified `Extreme-Yaw-60` (`n=60`, Pooled InceptionV3 FID)\n")
    md.append("| Arm | Open-MAE ↓ | LMD_norm ↓ | Open-r ↑ | Vel-r ↑ | Tenengrad ↑ | L1 ↓ | TDR | SyncNet ↑ | LSE-C ↑ | LSE-D ↓ | CSIM ↑ | FID_face ↓ | FID_full ↓ |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    display_order = [a for a in ("wav2lip_256", "dinet_256", "musetalk_v15", "latentsync_v16", "arm0_frozen_orig", "ablation_no_frontend_step1200", "pa_lora_full_step1200") if a in ey60["arms"]]
    for arm in display_order:
        d = ey60["arms"][arm]["gt_45_60"]
        md.append(
            f"| `{arm}` | {d['mouth_open_mae']} | {d['lip_lmd_norm']} | {d['mouth_open_pearson_r']} | {d['mouth_vel_pearson_r']} | "
            f"{d['mouth_tenengrad_ratio']} | {d['mouth_l1']} | {d['mouth_temp_diff_ratio']} | {d['syncnet_score']} | "
            f"{d['lse_c']} | {d['lse_d']} | {d['csim']} | {d['fid_face']} | {d['fid_full']} |"
        )
    if "gt_45_60" in ey60["three_seed_stats"]:
        s3 = ey60["three_seed_stats"]["gt_45_60"]
        md.append(
            f"| **`PA-LoRA` (3-seed)** | {s3['mouth_open_mae']['mean']}±{s3['mouth_open_mae']['std']} | {s3['lip_lmd_norm']['mean']}±{s3['lip_lmd_norm']['std']} | "
            f"{s3['mouth_open_pearson_r']['mean']}±{s3['mouth_open_pearson_r']['std']} | {s3['mouth_vel_pearson_r']['mean']}±{s3['mouth_vel_pearson_r']['std']} | "
            f"{s3['mouth_tenengrad_ratio']['mean']} | {s3['mouth_l1']['mean']} | {s3['mouth_temp_diff_ratio']['mean']} | {s3['syncnet_score']['mean']} | "
            f"{s3['lse_c']['mean']}±{s3['lse_c']['std']} | {s3['lse_d']['mean']} | {s3['csim']['mean']}±{s3['csim']['std']} | "
            f"{s3['fid_face']['mean']}±{s3['fid_face']['std']} | {s3['fid_full']['mean']}±{s3['fid_full']['std']} |"
        )
    md.append("")
    md.append("## 2. `Cross-Audio-40` (`n=40`: `24 >45°` + `16 30°–45°`)\n")
    for btag, title in (("all_40", "All 40 Pairs"), ("gt_45_24", ">45° Subset (n=24)")):
        md.append(f"### {title}\n")
        md.append("| Arm | n | LSE-C ↑ | LSE-D ↓ | SyncNet ↑ | Tenengrad ↑ | TDR | CSIM ↑ | FID_face ↓ | FID_full ↓ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in [a for a in ("wav2lip_256", "dinet_256", "musetalk_v15", "latentsync_v16", "arm0_frozen_orig", "pa_lora_v2_s456") if a in ca_summary["arms"]]:
            d = ca_summary["arms"][arm][btag]
            md.append(f"| `{arm}` | {d['n']} | {d['lse_c']} | {d['lse_d']} | {d['syncnet_score']} | {d['mouth_tenengrad_ratio']} | {d['mouth_temp_diff_ratio']} | {d['csim']} | {d['fid_face']} | {d['fid_full']} |")
        md.append("")
    md.append("## 3. `test_ok (200)` Key Buckets (`overall_celebvhq`, `30_45`, `15_30`, `le_15`, `hdtf_holdout`, `hdtf_all`)\n")
    for bk in ("overall_celebvhq", "30_45", "15_30", "le_15", "hdtf_holdout", "hdtf_all"):
        md.append(f"### `{bk}`\n")
        md.append("| Arm | n | Open-MAE ↓ | LMD_norm ↓ | Open-r ↑ | Tenengrad ↑ | SSIM ↑ | SyncNet ↑ | LSE-C ↑ | CSIM ↑ | FID_face ↓ |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in [a for a in ("wav2lip_256", "dinet_256", "musetalk_v15", "latentsync_v16", "arm0_frozen_orig", "ablation_no_gate_step1200", "pa_lora_v2_s456") if a in t200_summary["arms"]]:
            d = t200_summary["arms"][arm][bk]
            md.append(f"| `{arm}` | {d['n']} | {d['mouth_open_mae']} | {d['lip_lmd_norm']} | {d['mouth_open_pearson_r']} | {d['mouth_tenengrad_ratio']} | {d['mouth_ssim']} | {d['syncnet_score']} | {d['lse_c']} | {d['csim']} | {d['fid_face']} |")
        md.append("")

    (out_dir / "p2_master_tables.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[{now_iso()}] Wrote P2 master tables & JSONs to {out_dir}")


if __name__ == "__main__":
    main()
