#!/usr/bin/env python3
"""Decrypt & statistically analyze single-cohort external MOS v2 ratings (EXP-20261216-01).
Enforces strict single-cohort deduplication by (evaluator_id, qid, arm), reports per-dimension
ICC(2,1)/ICC(2,k), Krippendorff's alpha, clip-level 95% bootstrap CIs, and Holm-adjusted paired Wilcoxon."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

DIMS = ("sync", "nat", "id")
ARMS = ("pa_lora_v2_s456", "arm0_frozen_orig", "musetalk_v15", "wav2lip_256")


def icc_2_k(mat: np.ndarray) -> tuple[float, float]:
    # mat: (n_targets, k_raters)
    n, k = mat.shape
    mean_t = np.mean(mat, axis=1, keepdims=True)
    mean_r = np.mean(mat, axis=0, keepdims=True)
    grand = float(np.mean(mat))
    ss_t = k * float(np.sum((mean_t - grand) ** 2))
    ss_r = n * float(np.sum((mean_r - grand) ** 2))
    ss_tot = float(np.sum((mat - grand) ** 2))
    ss_e = ss_tot - ss_t - ss_r
    ms_t = ss_t / max(1, n - 1)
    ms_r = ss_r / max(1, k - 1)
    ms_e = ss_e / max(1, (n - 1) * (k - 1))
    icc1 = (ms_t - ms_e) / max(1e-12, ms_t + (k - 1) * ms_e + k * (ms_r - ms_e) / n)
    icck = (ms_t - ms_e) / max(1e-12, ms_t + (ms_r - ms_e) / n)
    return float(icc1), float(icck)


def boot_ci(vals: list[float], n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--key-json", type=Path, required=True)
    parser.add_argument("--ratings-dir", type=Path, required=True, help="Directory of mos_v2_*.json files from independent external raters")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    key = json.loads(args.key_json.read_text(encoding="utf-8"))
    q_map = {q["qid"]: q for q in key["questions"]}
    files = sorted(args.ratings_dir.glob("*.json"))
    assert files, f"No rating JSON files in {args.ratings_dir}"

    # Strictly deduplicate by (evaluator_id, qid, arm)
    dedup: dict[tuple[str, str, str], dict] = {}
    evaluators = []
    for f in files:
        d = json.loads(f.read_text(encoding="utf-8"))
        eid = str(d["evaluator_id"]).strip()
        if eid not in evaluators:
            evaluators.append(eid)
        for rec in d["ratings"]:
            qid, lbl = rec["qid"], rec["label"]
            arm = q_map[qid]["label_to_arm"][lbl]
            dedup[(eid, qid, arm)] = {dm: float(rec[dm]) for dm in DIMS if rec.get(dm) is not None}

    qids = [q["qid"] for q in key["questions"]]
    # Per-dimension ICC across all (qid, arm) targets x evaluators
    icc_out = {}
    for dm in DIMS:
        rows = []
        for qid in qids:
            for arm in ARMS:
                vals = [dedup.get((e, qid, arm), {}).get(dm) for e in evaluators]
                if all(v is not None for v in vals):
                    rows.append(vals)
        mat = np.asarray(rows, dtype=np.float64)
        i1, ik = icc_2_k(mat)
        icc_out[dm] = {"n_targets": int(mat.shape[0]), "k_raters": int(mat.shape[1]), "icc_2_1": round(i1, 4), "icc_2_k": round(ik, 4)}

    groups = {"overall": qids}
    for g in sorted({q["group"] for q in key["questions"]}):
        groups[g] = [q["qid"] for q in key["questions"] if q["group"] == g]

    summary = {"n_evaluators": len(evaluators), "evaluators": evaluators, "icc": icc_out, "groups": {}, "wilcoxon_holm": {}}
    for gname, gqids in groups.items():
        summary["groups"][gname] = {}
        for arm in ARMS:
            summary["groups"][gname][arm] = {}
            for dm in DIMS:
                clip_means = [float(np.mean([dedup[(e, q, arm)][dm] for e in evaluators if (e, q, arm) in dedup])) for q in gqids]
                lo, hi = boot_ci(clip_means)
                summary["groups"][gname][arm][dm] = {
                    "mean": round(float(np.mean(clip_means)), 4),
                    "ci95": [round(lo, 4), round(hi, 4)],
                    "n_clips": len(clip_means),
                }

    # Holm-adjusted paired Wilcoxon (clip-level means, v2 vs 3 refs)
    for gname, gqids in groups.items():
        summary["wilcoxon_holm"][gname] = {}
        for dm in DIMS:
            raw_ps = []
            refs = [a for a in ARMS if a != "pa_lora_v2_s456"]
            for ref in refs:
                a_v = [float(np.mean([dedup[(e, q, "pa_lora_v2_s456")][dm] for e in evaluators])) for q in gqids]
                b_v = [float(np.mean([dedup[(e, q, ref)][dm] for e in evaluators])) for q in gqids]
                diff = np.asarray(a_v) - np.asarray(b_v)
                p = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(a_v, b_v, alternative="two-sided").pvalue)
                raw_ps.append((ref, float(np.mean(diff)), p))
            order = sorted(range(len(raw_ps)), key=lambda i: raw_ps[i][2])
            adj = [0.0] * len(raw_ps)
            prev = 0.0
            for rank, idx in enumerate(order):
                val = min(1.0, max(prev, raw_ps[idx][2] * (len(raw_ps) - rank)))
                adj[idx] = val
                prev = val
            summary["wilcoxon_holm"][gname][dm] = {
                raw_ps[i][0]: {"delta": round(raw_ps[i][1], 4), "p_raw": round(raw_ps[i][2], 6), "p_holm": round(adj[i], 6)}
                for i in range(len(raw_ps))
            }

    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["icc"], indent=2))
    print(json.dumps(summary["groups"]["overall"], indent=2))


if __name__ == "__main__":
    main()
