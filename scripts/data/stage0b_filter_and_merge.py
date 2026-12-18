#!/usr/bin/env python3
"""EXP-20261213-01 Stage 0b Step 3: Audit supplemented gt_45 training clips with SyncNet v2,
filter by identical active-speech rules, verify zero ytid leakage, and emit final train_clean_v2_final_manifest.json."""

from __future__ import annotations

import os
import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from stage0_audit_and_clean import (  # noqa: E402
    FaceAnalysis,
    SyncNetS,
    audit_split,
    now_iso,
    sha256_file,
    summarize_strata,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sup-manifest", type=Path, default=Path("data/work_data_train_gt45_sup_v2/gt45_sup_raw_manifest.json"))
    parser.add_argument("--base-clean-manifest", type=Path, default=Path("runs/EXP-20261213-01/results/train_clean_v2_manifest.json"))
    parser.add_argument("--test-manifest", type=Path, default=Path("data/test_manifest_v1.json"))
    parser.add_argument("--gt45-ext-manifest", type=Path, default=Path("manifests/gt45_ext_manifest_v1.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/EXP-20261213-01/results"))
    parser.add_argument("--syncnet-model", type=Path, default=Path(os.environ.get("SYNCNET_V2_MODEL", "third_party/syncnet_v2/syncnet_v2.model")))
    parser.add_argument("--insightface-root", type=Path, default=Path(os.environ.get("INSIGHTFACE_ROOT", "third_party/insightface")))
    parser.add_argument("--open-std-min", type=float, default=0.02)
    parser.add_argument("--ds-blank-max", type=float, default=0.85)
    parser.add_argument("--lse-c-min", type=float, default=2.0)
    args = parser.parse_args()

    t0 = time.time()
    sup_man = json.loads(args.sup_manifest.read_text(encoding="utf-8"))
    base_clean = json.loads(args.base_clean_manifest.read_text(encoding="utf-8"))
    test_man = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    gt45_ext_man = json.loads(args.gt45_ext_manifest.read_text(encoding="utf-8"))

    sup_items = sup_man["sup_ok"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    app = FaceAnalysis(
        name="buffalo_l",
        root=str(args.insightface_root),
        allowed_modules=["detection"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_thresh=0.4, det_size=(320, 320))
    det_model = app.models["detection"]

    sync_model = SyncNetS(num_layers_in_fc_layers=1024).to(device).eval()
    sync_state = torch.load(str(args.syncnet_model), map_location="cpu", weights_only=True)
    sync_model.load_state_dict(sync_state, strict=True)

    sup_rows = audit_split(
        "train_gt45_sup_v2",
        sup_items,
        {},
        det_model,
        sync_model,
        device,
        args.out_dir / "audit_cache" / "audit_train_gt45_sup_v2.json",
    )
    del app, sync_model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    sup_clean = [
        r for r in sup_rows
        if r["open_std"] >= args.open_std_min
        and r["ds_blank_rate"] <= args.ds_blank_max
        and r["gt_real_sync_valid"]
        and r["gt_real_lse_c"] is not None
        and r["gt_real_lse_c"] >= args.lse_c_min
        and float(r.get("p90_abs_yaw_25fps", 0.0)) > 45.0
    ]

    # Strict zero-leakage verification against val, test, gt45_ext, and base train
    yt_val = {r["ytb_id"] for r in base_clean["val_ok"] if r["source"] == "celebvhq"}
    yt_test = {r["ytb_id"] for r in test_man["test_ok"] if r["source"] == "celebvhq"}
    yt_ext = {r["ytb_id"] for r in gt45_ext_man["test_ok"]}
    yt_sup = {r["ytb_id"] for r in sup_clean}
    yt_base = {r["ytb_id"] for r in base_clean["train_clean"]}

    leak = {
        "sup_x_val": len(yt_sup & yt_val),
        "sup_x_test": len(yt_sup & yt_test),
        "sup_x_gt45_ext": len(yt_sup & yt_ext),
        "sup_x_base_train": len(yt_sup & yt_base),
    }
    print(f"[{now_iso()}] Stage 0b leakage check: {leak}", flush=True)
    assert all(v == 0 for v in leak.values()), f"LEAKAGE DETECTED: {leak}"

    merged_train = list(base_clean["train_clean"]) + sup_clean
    gt45_total = sum(1 for r in merged_train if r["angle_bucket_p90"] == "gt_45")

    final_manifest = {
        "experiment": "EXP-20261213-01",
        "generated_at": now_iso(),
        "criteria": base_clean["criteria"],
        "leakage_check": {**base_clean["leakage_check"], **leak},
        "gate_g0_final": {
            "zero_leakage_pass": True,
            "base_gt45_clean_count": base_clean["gate_g0"]["gt45_clean_count"],
            "sup_raw_ok_count": len(sup_rows),
            "sup_clean_added_count": len(sup_clean),
            "final_gt45_clean_count": gt45_total,
            "gt45_threshold": 40,
            "gate_g0_pass": gt45_total >= 40,
        },
        "summary_sup_clean": summarize_strata(sup_clean),
        "summary_final_train": summarize_strata(merged_train),
        "train_clean": merged_train,
        "val_ok": base_clean["val_ok"],
    }
    p_final = args.out_dir / "train_clean_v2_final_manifest.json"
    p_final.write_text(json.dumps(final_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    summary_0b = {
        "experiment": "EXP-20261213-01",
        "stage": "0b",
        "generated_at": now_iso(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "gate_g0_final": final_manifest["gate_g0_final"],
        "summary_sup_all": summarize_strata(sup_rows),
        "summary_sup_clean": final_manifest["summary_sup_clean"],
        "summary_final_train": final_manifest["summary_final_train"],
    }
    p_sum = args.out_dir / "stage0b_summary.json"
    p_sum.write_text(json.dumps(summary_0b, ensure_ascii=False, indent=2), encoding="utf-8")

    hash_targets = [
        p_sum,
        p_final,
        args.out_dir / "audit_cache" / "audit_train_gt45_sup_v2.json",
    ]
    hlines = [f"{sha256_file(p)}  {p.relative_to(args.out_dir).as_posix()}" for p in hash_targets]
    (args.out_dir / "hashes_stage0b.sha256").write_text("\n".join(hlines) + "\n", encoding="utf-8")

    print("=== STAGE 0B SUMMARY ===")
    print(json.dumps(summary_0b, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
