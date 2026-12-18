#!/usr/bin/env python3
"""Unified internal + B1 geometric + upper-face preservation evaluator for Stage 1 (EXP-20261213-02)."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import mediapipe as mp_lib
import numpy as np
import torch

EXP26_REPRO = Path(__file__).resolve().parents[2] / "palora"
THIS_DIR = Path(__file__).resolve().parent
for _p in (EXP26_REPRO, THIS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_exp01_full_ablation import (  # noqa: E402
    MOUTH_LIP_INDEX,
    SyncNetPerception,
    normalized_mouth_opening,
    ssim_patch,
    tenengrad,
)
from run_stage1_frontend_ablation import PROBE12_CLIP_IDS, load_entries  # noqa: E402

FOREHEAD_TOP_IDX = 10
CHIN_BOTTOM_IDX = 152


def extract_lip_norm_and_open(landmarks, width: int, height: int):
    open_v = normalized_mouth_opening(landmarks)
    pts = np.array(
        [[landmarks[idx].x * width, landmarks[idx].y * height] for idx in MOUTH_LIP_INDEX],
        dtype=np.float64,
    )
    pts_centered = pts - np.mean(pts, axis=0, keepdims=True)
    fh = math.hypot(
        (landmarks[FOREHEAD_TOP_IDX].x - landmarks[CHIN_BOTTOM_IDX].x) * width,
        (landmarks[FOREHEAD_TOP_IDX].y - landmarks[CHIN_BOTTOM_IDX].y) * height,
    )
    pts_norm = (pts_centered / max(fh, 1e-6)).astype(np.float32)
    return open_v, pts_norm

TZ_SH = timezone(timedelta(hours=8))


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if int(np.sum(m)) < 4:
        return float("nan")
    aa, bb = a[m], b[m]
    if np.std(aa) < 1e-8 or np.std(bb) < 1e-8:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def eval_arm_videos(
    arm_name: str,
    entries: list[dict],
    vid_dir: Path,
    syncnet_ckpt: Path,
    eval_strata: dict | None = None,
) -> dict:
    t0 = time.time()
    sync_net = SyncNetPerception(str(syncnet_ckpt)).cuda().eval()
    face_mesh = mp_lib.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True, min_detection_confidence=0.5,
    )

    rows = []
    try:
        for ent in entries:
            cid = ent["clip_id"]
            cdir = Path(ent["clip_dir"])
            usable_t = ent["usable_t"]
            mp4 = vid_dir / f"{cid}.mp4"
            if not mp4.exists():
                raise FileNotFoundError(f"Missing MP4 for {arm_name}: {mp4}")

            with np.load(cdir / "meta.npz") as meta:
                lms_crop = meta["lms_crop"][:usable_t]
                crop_boxes = meta["crop_boxes"][:usable_t]
                pad = int(meta["pad"])
                yaws = meta["yaws"][:usable_t]
            ds = np.load(Path(ent["ds_npy_path"]))[:usable_t]

            cap = cv2.VideoCapture(str(mp4))
            gen_frames = []
            while len(gen_frames) < usable_t:
                ok, fr = cap.read()
                if not ok:
                    break
                gen_frames.append(fr)
            cap.release()
            assert len(gen_frames) == usable_t, f"Frame mismatch {mp4}: {len(gen_frames)} vs {usable_t}"

            gt_frames = [cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg")) for t in range(usable_t)]

            ts_grid = list(range(0, usable_t, 2))
            gt_opens, gn_opens, lmd_list = [], [], []
            l1_list, ssim_list, psnr_list, ten_ratios, upper_l1_list = [], [], [], [], []
            gt_diffs, gn_diffs = [], []
            prev_gt_m, prev_gn_m = None, None
            gen_crops_rgb01 = []

            for t in range(usable_t):
                x0, y0, x1, y1, _ = [int(v) for v in crop_boxes[t]]
                gt_pad = cv2.copyMakeBorder(gt_frames[t], pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
                gn_pad = cv2.copyMakeBorder(gen_frames[t], pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
                gt_c = cv2.resize(cv2.cvtColor(gt_pad[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (320, 416), interpolation=cv2.INTER_AREA)
                gn_c = cv2.resize(cv2.cvtColor(gn_pad[y0:y1, x0:x1], cv2.COLOR_BGR2RGB), (320, 416), interpolation=cv2.INTER_AREA)
                gen_crops_rgb01.append(gn_c.astype(np.float32) / 255.0)

                # Upper-face preservation (top 48% of face crop: forehead/eyes/glasses/nose bridge)
                upper_l1_list.append(float(np.mean(np.abs(gn_c[:200, :, :].astype(np.float64) - gt_c[:200, :, :].astype(np.float64)))))

                # Mouth ROI box around lip landmarks
                pts = lms_crop[t, MOUTH_LIP_INDEX, :]
                mx0 = max(0, int(np.min(pts[:, 0])) - 20)
                mx1 = min(320, int(np.max(pts[:, 0])) + 20)
                my0 = max(0, int(np.min(pts[:, 1])) - 20)
                my1 = min(416, int(np.max(pts[:, 1])) + 20)
                if mx1 - mx0 < 16 or my1 - my0 < 16:
                    mx0, mx1, my0, my1 = 96, 224, 192, 320

                gt_m = gt_c[my0:my1, mx0:mx1]
                gn_m = gn_c[my0:my1, mx0:mx1]
                diff_m = np.abs(gn_m.astype(np.float64) - gt_m.astype(np.float64))
                l1_list.append(float(np.mean(diff_m)))
                mse = float(np.mean(diff_m * diff_m))
                psnr_list.append(10.0 * math.log10((255.0 * 255.0) / max(mse, 1e-12)))

                gt_g = cv2.cvtColor(gt_m, cv2.COLOR_RGB2GRAY)
                gn_g = cv2.cvtColor(gn_m, cv2.COLOR_RGB2GRAY)
                ssim_list.append(ssim_patch(gn_g, gt_g))
                t_gt = tenengrad(gt_g)
                if t_gt > 1e-6:
                    ten_ratios.append(tenengrad(gn_g) / t_gt)

                if prev_gt_m is not None and prev_gt_m.shape == gt_m.shape:
                    gt_diffs.append(float(np.mean(np.abs(gt_m.astype(np.float64) - prev_gt_m.astype(np.float64)))))
                    gn_diffs.append(float(np.mean(np.abs(gn_m.astype(np.float64) - prev_gn_m.astype(np.float64)))))
                prev_gt_m, prev_gn_m = gt_m, gn_m

            for t in ts_grid:
                h, w = gt_frames[t].shape[:2]
                r_gt = face_mesh.process(cv2.cvtColor(gt_frames[t], cv2.COLOR_BGR2RGB))
                r_gn = face_mesh.process(cv2.cvtColor(gen_frames[t], cv2.COLOR_BGR2RGB))
                if r_gt.multi_face_landmarks and r_gn.multi_face_landmarks:
                    o_gt, p_gt = extract_lip_norm_and_open(r_gt.multi_face_landmarks[0].landmark, w, h)
                    o_gn, p_gn = extract_lip_norm_and_open(r_gn.multi_face_landmarks[0].landmark, w, h)
                    gt_opens.append(o_gt)
                    gn_opens.append(o_gn)
                    lmd_list.append(float(np.mean(np.linalg.norm(p_gn - p_gt, axis=1))))
                else:
                    gt_opens.append(float("nan"))
                    gn_opens.append(float("nan"))

            gt_o = np.asarray(gt_opens, dtype=np.float64)
            gn_o = np.asarray(gn_opens, dtype=np.float64)
            valid = np.isfinite(gt_o) & np.isfinite(gn_o)
            open_mae = float(np.mean(np.abs(gn_o[valid] - gt_o[valid]))) if np.any(valid) else float("nan")
            open_r = safe_pearson(gt_o, gn_o)
            vel_r = safe_pearson(np.diff(gt_o), np.diff(gn_o))
            lmd_norm = float(np.mean(lmd_list)) if lmd_list else float("nan")
            tdr = float(np.mean(gn_diffs) / max(1e-6, np.mean(gt_diffs))) if gt_diffs else float("nan")

            # Internal SyncNet score (5-frame windows)
            sync_scores = []
            with torch.no_grad():
                for s in range(0, usable_t - 8, 5):
                    clip5 = np.stack([gen_crops_rgb01[k][128:384, 32:288, :] for k in range(s + 2, s + 7)], axis=0)
                    clip5_t = torch.from_numpy(clip5).permute(0, 3, 1, 2).reshape(1, 15, 256, 256).float().cuda()
                    ds9_t = torch.from_numpy(ds[s:s + 9]).permute(1, 0).unsqueeze(0).float().cuda()
                    sc = float(sync_net(clip5_t, ds9_t).mean().item())
                    if math.isfinite(sc):
                        sync_scores.append(sc)

            tag_info = eval_strata["tags_by_clip"].get(cid, {}) if eval_strata else {}
            rows.append({
                "clip_id": cid,
                "bucket": ent["angle_bucket_p90"],
                "source": ent["source"],
                "tags": {
                    "active_speech": bool(tag_info.get("active_speech", False)),
                    "low_light": bool(tag_info.get("low_light", False)),
                    "dynamic_turn": bool(tag_info.get("dynamic_turn", False)),
                    "cross_zero_swing": bool(tag_info.get("cross_zero_swing", False)),
                },
                "open_mae": round(open_mae, 5) if math.isfinite(open_mae) else None,
                "lmd_norm": round(lmd_norm, 5) if math.isfinite(lmd_norm) else None,
                "open_r": round(open_r, 5) if math.isfinite(open_r) else None,
                "vel_r": round(vel_r, 5) if math.isfinite(vel_r) else None,
                "tenengrad": round(float(np.mean(ten_ratios)), 5) if ten_ratios else None,
                "mouth_l1": round(float(np.mean(l1_list)), 4),
                "mouth_ssim": round(float(np.mean(ssim_list)), 5),
                "mouth_psnr": round(float(np.mean(psnr_list)), 4),
                "upper_face_l1": round(float(np.mean(upper_l1_list)), 4),
                "tdr": round(tdr, 4) if math.isfinite(tdr) else None,
                "syncnet": round(float(np.mean(sync_scores)), 5) if sync_scores else None,
            })
    finally:
        face_mesh.close()
        del sync_net
        torch.cuda.empty_cache()

    def agg(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0}
        out = {"n": len(sub)}
        for k in ("open_mae", "lmd_norm", "open_r", "vel_r", "tenengrad", "mouth_l1", "mouth_ssim", "mouth_psnr", "upper_face_l1", "tdr", "syncnet"):
            vals = [r[k] for r in sub if r[k] is not None and math.isfinite(r[k])]
            out[k] = round(float(np.mean(vals)), 5) if vals else None
        return out

    summary = {
        "arm": arm_name,
        "elapsed_seconds": round(time.time() - t0, 2),
        "all": agg(rows),
        "celebvhq": agg([r for r in rows if r["source"] == "celebvhq"]),
        "gt_45": agg([r for r in rows if r["bucket"] == "gt_45"]),
        "30_45": agg([r for r in rows if r["bucket"] == "30_45"]),
        "hdtf": agg([r for r in rows if r["source"] == "hdtf"]),
        "active_speech": agg([r for r in rows if r["tags"]["active_speech"]]),
        "low_light": agg([r for r in rows if r["tags"]["low_light"]]),
        "dynamic_turn": agg([r for r in rows if r["tags"]["dynamic_turn"]]),
        "cross_zero_swing": agg([r for r in rows if r["tags"]["cross_zero_swing"]]),
        "per_clip": rows,
    }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", type=Path, default=Path("data/test_manifest_v1.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("runs/EXP-20261213-02"))
    parser.add_argument("--v1-vid-dir", type=Path, default=Path("runs/EXP-20261127-01/videos/pa_lora_full_step1200"))
    parser.add_argument("--syncnet-ckpt", type=Path, default=Path("weights/syncnet_256mouth.pth"))
    parser.add_argument("--strata-json", type=Path, default=Path("manifests/eval_strata_tags_v2.json"))
    parser.add_argument("--probe12", action="store_true")
    parser.add_argument("--arms", nargs="+", default=["v1_orig_infer", "A1_lip_cpam_smooth", "A1_A2_dyn_ref", "A1_A2_A3_local_paste"])
    args = parser.parse_args()

    entries = load_entries(args.manifest_path)
    if args.probe12:
        wanted = set(PROBE12_CLIP_IDS)
        entries = [e for e in entries if e["clip_id"] in wanted]
        sub_tag = "probe12"
    else:
        sub_tag = args.manifest_path.stem

    strata = json.loads(args.strata_json.read_text(encoding="utf-8")) if args.strata_json.exists() else None
    out_dir = args.exp_dir / "results" / sub_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    all_res = {}
    for arm in args.arms:
        vdir = args.v1_vid_dir if arm == "v1_orig_infer" else (args.exp_dir / "videos" / sub_tag / arm)
        res = eval_arm_videos(arm, entries, vdir, args.syncnet_ckpt, eval_strata=strata)
        all_res[arm] = res
        (out_dir / f"eval_{arm}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{now_iso()}] [{sub_tag}] {arm} all={res['all']} | celeb={res['celebvhq']} | hdtf={res['hdtf']}", flush=True)

    # Compact comparison table
    comp = {
        arm: {k: res[k] for k in ("all", "celebvhq", "gt_45", "30_45", "hdtf", "active_speech", "low_light", "dynamic_turn", "cross_zero_swing")}
        for arm, res in all_res.items()
    }
    (out_dir / "stage1_comparison_summary.json").write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== STAGE 1 COMPARISON ===")
    print(json.dumps(comp, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
