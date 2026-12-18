#!/usr/bin/env python3
"""Comprehensive statistical & integrity audit for single-cohort N=10 blind MOS evaluation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY_PATH = REPO_ROOT / "mos_blind_eval" / "mos_v2_blind_key.json"
RATINGS_DIR = REPO_ROOT / "mos_blind_eval" / "ratings_N10"
OUT_JSON = REPO_ROOT / "mos_blind_eval" / "mos_v2_analysis_N10.json"

ARMS = ("wav2lip_256", "musetalk_v15", "arm0_frozen_orig", "pa_lora_v2_s456")
ARM_NAME = {
    "wav2lip_256": "Wav2Lip-256",
    "musetalk_v15": "MuseTalk v1.5",
    "arm0_frozen_orig": "IPTalker Orig",
    "pa_lora_v2_s456": "PA-LoRA (Ours)",
}
DIMS = ("sync", "nat", "id")


def icc_2_k(mat: np.ndarray) -> tuple[float, float]:
    n, k = mat.shape
    mean_t = np.mean(mat, axis=1, keepdims=True)
    mean_r = np.mean(mat, axis=0, keepdims=True)
    grand = float(np.mean(mat))
    ss_t = k * float(np.sum((mean_t - grand) ** 2))
    ss_r = n * float(np.sum((mean_r - grand) ** 2))
    ss_tot = float(np.sum((mat - grand) ** 2))
    ss_e = ss_tot - ss_t - ss_r
    ms_t = ss_t / (n - 1)
    ms_r = ss_r / (k - 1)
    ms_e = ss_e / ((n - 1) * (k - 1))
    icc1 = (ms_t - ms_e) / (ms_t + (k - 1) * ms_e + k * (ms_r - ms_e) / n)
    icck = (ms_t - ms_e) / (ms_t + (ms_r - ms_e) / n)
    return float(icc1), float(icck)


def krippendorff_alpha_interval(mat: np.ndarray) -> float:
    n, k = mat.shape
    do_num = sum(2.0 * k * float(np.sum((mat[i] - np.mean(mat[i])) ** 2)) for i in range(n))
    do = do_num / (n * k * (k - 1))
    flat = mat.ravel()
    de = (2.0 * float(np.sum((flat - np.mean(flat)) ** 2))) / (len(flat) - 1)
    return float(1.0 - do / de)


def t_ci95(arr: list[float]) -> tuple[float, float]:
    a = np.asarray(arr, dtype=np.float64)
    m = float(np.mean(a))
    se = float(np.std(a, ddof=1)) / math.sqrt(len(a))
    half = float(t_dist.ppf(0.975, df=len(a) - 1)) * se
    return m, half


def boot_ci95(arr: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    a = np.asarray(arr, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    means = np.mean(a[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    q_map = {q["qid"]: q for q in key["questions"]}
    qids = [q["qid"] for q in key["questions"]]

    print("=== QUESTION GROUPS ===")
    grp_counts: dict[str, int] = {}
    for q in key["questions"]:
        grp_counts[q["group"]] = grp_counts.get(q["group"], 0) + 1
    for g, c in sorted(grp_counts.items()):
        qs = [q["qid"] for q in key["questions"] if q["group"] == g]
        print(f"  {g}: n={c} ({qs[0]}..{qs[-1]})")

    files = sorted(RATINGS_DIR.glob("*.json"))
    dedup: dict[tuple[str, str, str], dict[str, float]] = {}
    evaluators: list[str] = []
    rater_meta = []

    print("\n=== PER-RATER AUDIT ===")
    for f in files:
        raw = f.read_bytes()
        h = hashlib.sha256(raw).hexdigest()
        d = json.loads(raw.decode("utf-8"))
        eid = str(d["evaluator_id"]).strip()
        evaluators.append(eid)
        ts = d.get("submitted_at", "N/A")
        vals_all = []
        n_ratings = len(d["ratings"])
        for r in d["ratings"]:
            qid, lbl = r["qid"], r["label"]
            arm = q_map[qid]["label_to_arm"][lbl]
            rec = {dm: float(r[dm]) for dm in DIMS}
            for dm, v in rec.items():
                assert 1 <= v <= 5, f"Out of range: {eid} {qid} {dm}={v}"
            k = (eid, qid, arm)
            assert k not in dedup, f"Duplicate key {k}"
            dedup[k] = rec
            vals_all.extend([rec["sync"], rec["nat"], rec["id"]])
        rater_meta.append({
            "evaluator_id": eid,
            "file": f.name,
            "sha256": h,
            "submitted_at": ts,
            "n_video_ratings": n_ratings,
            "mean": round(float(np.mean(vals_all)), 4),
            "std": round(float(np.std(vals_all)), 4),
        })
        print(f"  {eid} | ts={ts} | n={n_ratings} | mean={np.mean(vals_all):.3f} | std={np.std(vals_all):.3f} | sha256={h[:12]}")

    assert len(dedup) == len(evaluators) * len(qids) * len(ARMS), f"Incomplete: {len(dedup)}"
    print(f"Completeness verified: {len(evaluators)} raters x {len(qids)} clips x 4 arms = {len(dedup)} video ratings ({len(dedup)*3} Likert scores), 0 missing, 0 dupes.")

    print("\n=== INTER-RATER RELIABILITY ===")
    icc_summary = {}
    all_rows = []
    for dm in DIMS:
        rows = []
        for q in qids:
            for arm in ARMS:
                row = [dedup[(e, q, arm)][dm] for e in evaluators]
                rows.append(row)
                all_rows.append(row)
        mat = np.asarray(rows, dtype=np.float64)
        i1, ik = icc_2_k(mat)
        ka = krippendorff_alpha_interval(mat)
        icc_summary[dm] = {"n_targets": int(mat.shape[0]), "k_raters": int(mat.shape[1]), "icc_2_1": round(i1, 4), "icc_2_k": round(ik, 4), "krippendorff_alpha": round(ka, 4)}
        print(f"  {dm:4s} (96x10): ICC(2,1)={i1:.4f}, ICC(2,10)={ik:.4f}, Krippendorff alpha={ka:.4f}")

    mat_all = np.asarray(all_rows, dtype=np.float64)
    i1_all, ik_all = icc_2_k(mat_all)
    ka_all = krippendorff_alpha_interval(mat_all)
    icc_summary["pooled_all_dims"] = {"n_targets": int(mat_all.shape[0]), "k_raters": int(mat_all.shape[1]), "icc_2_1": round(i1_all, 4), "icc_2_k": round(ik_all, 4), "krippendorff_alpha": round(ka_all, 4)}
    print(f"  ALL (288x10): ICC(2,1)={i1_all:.4f}, ICC(2,10)={ik_all:.4f}, Krippendorff alpha={ka_all:.4f}")

    corrs = np.corrcoef(mat_all.T)
    tri = corrs[np.triu_indices(len(evaluators), k=1)]
    print(f"  Pairwise rater Pearson r (across 288 items): mean={np.mean(tri):.4f}, min={np.min(tri):.4f}, max={np.max(tri):.4f}")

    groups: dict[str, list[str]] = {"overall": qids}
    for g in sorted(grp_counts.keys()):
        groups[g] = [q["qid"] for q in key["questions"] if q["group"] == g]
    non_frontal = [q["qid"] for q in key["questions"] if "frontal" not in q["group"].lower() and "hdtf" not in q["group"].lower()]
    if 0 < len(non_frontal) < len(qids):
        groups["large_yaw_all_gt30"] = non_frontal

    group_summary = {}
    print("\n=== STRATIFIED MEANS +- 95% t-CI (clip-level) ===")
    for gname, gqids in groups.items():
        group_summary[gname] = {"n_clips": len(gqids), "arms": {}}
        print(f"\n--- {gname} (n={len(gqids)}) ---")
        for arm in ARMS:
            group_summary[gname]["arms"][arm] = {}
            parts = []
            for dm in DIMS:
                cm = [float(np.mean([dedup[(e, q, arm)][dm] for e in evaluators])) for q in gqids]
                m, h = t_ci95(cm)
                blo, bhi = boot_ci95(cm)
                all_v = [dedup[(e, q, arm)][dm] for q in gqids for e in evaluators]
                _, h_obs = t_ci95(all_v)
                group_summary[gname]["arms"][arm][dm] = {
                    "mean": round(m, 4),
                    "t_ci95_half_clip": round(h, 4),
                    "t_ci95_half_obs": round(h_obs, 4),
                    "boot_ci95_clip": [round(blo, 4), round(bhi, 4)],
                }
                parts.append(f"{dm}={m:.3f}+-{h:.3f} (obs+-{h_obs:.3f})")
            print(f"  {ARM_NAME[arm]:16s}: " + " | ".join(parts))

    wilcox_summary = {}
    print("\n=== PAIRED WILCOXON (PA-LoRA vs refs) + HOLM + WIN COUNTS ===")
    refs = ("arm0_frozen_orig", "musetalk_v15", "wav2lip_256")
    for gname, gqids in groups.items():
        wilcox_summary[gname] = {}
        print(f"\n--- {gname} (n={len(gqids)}) ---")
        for dm in DIMS:
            raw_ps = []
            for ref in refs:
                a_clip = np.array([np.mean([dedup[(e, q, "pa_lora_v2_s456")][dm] for e in evaluators]) for q in gqids])
                b_clip = np.array([np.mean([dedup[(e, q, ref)][dm] for e in evaluators]) for q in gqids])
                diff = a_clip - b_clip
                wins = int(np.sum(diff > 1e-9))
                ties = int(np.sum(np.abs(diff) <= 1e-9))
                losses = int(np.sum(diff < -1e-9))
                p = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(a_clip, b_clip, alternative="two-sided").pvalue)
                a_r = np.array([np.mean([dedup[(e, q, "pa_lora_v2_s456")][dm] for q in gqids]) for e in evaluators])
                b_r = np.array([np.mean([dedup[(e, q, ref)][dm] for q in gqids]) for e in evaluators])
                rdiff = a_r - b_r
                rwins = int(np.sum(rdiff > 1e-9))
                rties = int(np.sum(np.abs(rdiff) <= 1e-9))
                rp = 1.0 if np.allclose(rdiff, 0.0) else float(wilcoxon(a_r, b_r, alternative="two-sided").pvalue)
                raw_ps.append((ref, float(np.mean(diff)), p, wins, ties, losses, rwins, rties, rp))
            order = sorted(range(len(raw_ps)), key=lambda i: raw_ps[i][2])
            adj = [0.0] * len(raw_ps)
            prev = 0.0
            for rank, idx in enumerate(order):
                adj[idx] = min(1.0, max(prev, raw_ps[idx][2] * (len(raw_ps) - rank)))
                prev = adj[idx]
            wilcox_summary[gname][dm] = {}
            for i, (ref, dlt, p, w, t_, l, rw, rt, rp) in enumerate(raw_ps):
                wilcox_summary[gname][dm][ref] = {
                    "delta": round(dlt, 4),
                    "clip_p_raw": round(p, 6),
                    "clip_p_holm": round(adj[i], 6),
                    "clip_wtl": [w, t_, l],
                    "rater_wins": rw,
                    "rater_ties": rt,
                    "rater_p_raw": round(rp, 6),
                }
                print(f"  {dm:4s} vs {ARM_NAME[ref]:14s}: delta={dlt:+.4f} | clip_p={p:.6f} (Holm={adj[i]:.6f}) W/T/L={w}/{t_}/{l} | rater={rw}/10 (t={rt}, p={rp:.5f})")

    out = {
        "n_evaluators": len(evaluators),
        "n_clips": len(qids),
        "n_video_ratings": len(dedup),
        "n_likert_scores": len(dedup) * 3,
        "raters": rater_meta,
        "icc": icc_summary,
        "pairwise_rater_r": {"mean": round(float(np.mean(tri)), 4), "min": round(float(np.min(tri)), 4), "max": round(float(np.max(tri)), 4)},
        "groups": group_summary,
        "wilcoxon_holm": wilcox_summary,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved audit JSON to {OUT_JSON}")


if __name__ == "__main__":
    main()
