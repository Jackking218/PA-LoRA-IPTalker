#!/usr/bin/env python3
"""Unified external metrics evaluator: SyncNet v2 (LSE-C/LSE-D), ArcFace (CSIM), InceptionV3 (FID) (EXP-20261127-01)."""

import os
import argparse
import gc
import json
import math
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3
from scipy import signal
from scipy.io import wavfile

KDTALKER_ROOT = Path(os.environ.get("INSIGHTFACE_REPO", "third_party/insightface_repo"))
SYNCNET_VENDOR = Path(os.environ.get("SYNCNET_VENDOR_DIR", "third_party/syncnet_v2"))
if str(KDTALKER_ROOT) not in sys.path:
    sys.path.insert(0, str(KDTALKER_ROOT))
if str(SYNCNET_VENDOR) not in sys.path:
    sys.path.insert(0, str(SYNCNET_VENDOR))

from SyncNetModel import S as SyncNetS  # noqa: E402
import python_speech_features  # noqa: E402
from src.utils.dependencies.insightface.app import FaceAnalysis  # noqa: E402
from src.utils.dependencies.insightface.utils import face_align  # noqa: E402

TZ_SH = timezone(timedelta(hours=8))
BUCKET_ORDER = ("gt_45", "30_45", "15_30", "le_15", "hdtf_val_ref", "hdtf_holdout")


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def load_test_entries(manifest_path: Path) -> list:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = []
    for item in man["test_ok"]:
        cdir = Path(item["clip_dir"])
        meta = np.load(cdir / "meta.npz")
        ds = np.load(Path(item["ds_npy_path"]))
        usable_t = min(int(meta["lms_crop"].shape[0]), int(ds.shape[0]), int(meta["yaws"].shape[0]))
        if usable_t < 12:
            continue
        ent = dict(item)
        ent["usable_t"] = usable_t
        entries.append(ent)
    return entries


def read_clip_frames_bgr(ent: dict, vid_dir: Path = None) -> list:
    usable_t = ent["usable_t"]
    if vid_dir is None:
        cdir = Path(ent["clip_dir"])
        return [cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg")) for t in range(usable_t)]
    mp4 = vid_dir / f"{ent['clip_id']}.mp4"
    cap = cv2.VideoCapture(str(mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4}")
    frames = []
    while len(frames) < usable_t:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if len(frames) != usable_t:
        raise RuntimeError(f"Frame count mismatch for {mp4}: got {len(frames)}, expected {usable_t}")
    return frames


def crop_face_square_rgb(frame_bgr: np.ndarray, crop_box: np.ndarray, pad: int, out_size: int = 256) -> np.ndarray:
    x0, y0, x1, y1, _ = [int(v) for v in crop_box]
    padded = cv2.copyMakeBorder(frame_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    patch_bgr = cv2.resize(padded[y0:y1, x0:x1], (out_size, out_size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2RGB)


def detect_kps_and_boxes_det10g(det_model, frames_bgr: list, lms_orig: np.ndarray, step: int = 2):
    T = len(frames_bgr)
    boxes = np.full((T, 4), np.nan, dtype=np.float64)
    kps5_det = np.full((T, 5, 2), np.nan, dtype=np.float64)
    sampled_indices = list(range(0, T, step))
    if (T - 1) not in sampled_indices:
        sampled_indices.append(T - 1)
    hits = 0
    for t in sampled_indices:
        bboxes, kpss = det_model.detect(frames_bgr[t], max_num=0, metric="default")
        if bboxes is not None and len(bboxes) > 0:
            best_i = int(np.argmax(bboxes[:, 4]))
            boxes[t] = bboxes[best_i, :4]
            if kpss is not None and len(kpss) > best_i:
                kps5_det[t] = kpss[best_i]
            hits += 1

    det_rate = float(hits) / float(max(1, len(sampled_indices)))
    good = np.isfinite(boxes).all(axis=1)
    used_gt_fb = False
    if good.any():
        idx_all = np.arange(T)
        idx_good = np.flatnonzero(good)
        for k in range(4):
            boxes[:, k] = np.interp(idx_all, idx_good, boxes[idx_good, k])
    else:
        used_gt_fb = True
        for t in range(T):
            pts = lms_orig[t]
            boxes[t] = [float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))]
    return boxes, kps5_det, det_rate, used_gt_fb


def extract_syncnet_crops_from_boxes(frames_bgr: list, boxes: np.ndarray) -> np.ndarray:
    T = len(frames_bgr)
    sizes = signal.medfilt(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) / 2.0, 13)
    xs = signal.medfilt((boxes[:, 0] + boxes[:, 2]) / 2.0, 13)
    ys = signal.medfilt((boxes[:, 1] + boxes[:, 3]) / 2.0, 13)
    out = []
    for i in range(T):
        bs = max(8.0, float(sizes[i]))
        pad = int(bs * 1.8)
        img = np.pad(frames_bgr[i], ((pad, pad), (pad, pad), (0, 0)), "constant", constant_values=110)
        cx, cy = xs[i] + pad, ys[i] + pad
        y0 = max(0, int(cy - bs))
        y1 = min(img.shape[0], int(cy + bs * 1.8))
        x0 = max(0, int(cx - bs * 1.4))
        x1 = min(img.shape[1], int(cx + bs * 1.4))
        face = img[y0:y1, x0:x1]
        if face.size == 0:
            face = frames_bgr[i]
        out.append(cv2.resize(face, (224, 224)))
    return np.stack(out)


def compute_syncnet_v2(sync_model, frames_bgr: list, boxes: np.ndarray, wav_path: Path, device: str) -> dict:
    sr, audio = wavfile.read(str(wav_path))
    if sr != 16000 or audio.ndim != 1:
        raise ValueError(f"Expected 16kHz mono wav, got sr={sr}, shape={audio.shape}")
    if audio.dtype != np.int16:
        audio = np.clip(np.rint(audio * 32767.0), -32768, 32767).astype(np.int16)

    mfcc = python_speech_features.mfcc(audio, sr).T.astype(np.float32)
    last = min(len(frames_bgr), len(audio) // 640) - 5
    vshift = 15
    if last <= 2 * vshift or mfcc.shape[1] < (last - 1) * 4 + 20:
        return {"lse_c": float("nan"), "lse_d": float("nan"), "sync_d0": float("nan"), "sync_offset": None, "sync_valid": False}

    crops_224 = extract_syncnet_crops_from_boxes(frames_bgr, boxes)
    vf, af = [], []
    bs = 16
    with torch.no_grad():
        for i in range(0, last, bs):
            starts = range(i, min(last, i + bs))
            vb = np.stack([crops_224[k:k + 5].transpose(3, 0, 1, 2) for k in starts])
            ab = np.stack([mfcc[:, k * 4:k * 4 + 20] for k in starts])[:, None]
            vf.append(sync_model.forward_lip(torch.from_numpy(vb).float().to(device)).cpu())
            af.append(sync_model.forward_aud(torch.from_numpy(ab).float().to(device)).cpu())
    visual = torch.cat(vf, dim=0)
    acoustic = torch.cat(af, dim=0)
    padded = F.pad(acoustic, (0, 0, vshift, vshift))
    mdist = torch.stack([F.pairwise_distance(visual, padded[k:k + len(acoustic)]).mean() for k in range(2 * vshift + 1)])
    idx = int(mdist.argmin())
    lse_d = float(mdist[idx].item())
    lse_c = float((mdist.median() - mdist[idx]).item())
    d0 = float(mdist[vshift].item())
    offset = int(vshift - idx)
    return {"lse_c": lse_c, "lse_d": lse_d, "sync_d0": d0, "sync_offset": offset, "sync_valid": True}


def gt_kps5_from_facemesh(lms_orig_t: np.ndarray) -> np.ndarray:
    # MediaPipe 478-pt: 468 right iris (img left), 473 left iris (img right), 1 nose, 61 & 291 mouth corners
    if lms_orig_t.shape[0] >= 474:
        le = lms_orig_t[468]
        re = lms_orig_t[473]
    else:
        le = 0.5 * (lms_orig_t[33] + lms_orig_t[133])
        re = 0.5 * (lms_orig_t[362] + lms_orig_t[263])
    return np.stack([le, re, lms_orig_t[1], lms_orig_t[61], lms_orig_t[291]], axis=0).astype(np.float32)


def extract_arcface_embeddings(det_model, rec_model, frames_bgr: list, lms_orig: np.ndarray, sample_indices: list):
    aligned_imgs = []
    det_hits = 0
    for t in sample_indices:
        fr = frames_bgr[t]
        bboxes, kpss = det_model.detect(fr, max_num=0, metric="default")
        kps = None
        if bboxes is not None and len(bboxes) > 0 and kpss is not None and len(kpss) > 0:
            best_i = int(np.argmax(bboxes[:, 4]))
            kps = kpss[best_i]
            det_hits += 1
        else:
            kps = gt_kps5_from_facemesh(lms_orig[t])
        aligned = face_align.norm_crop(fr, landmark=kps, image_size=112)
        aligned_imgs.append(aligned)

    feats = rec_model.get_feat(aligned_imgs)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-12)
    return feats.astype(np.float32), float(det_hits) / float(max(1, len(sample_indices)))


@torch.no_grad()
def extract_inception_feats(inc_model, imgs_rgb_u8: list, device: str, batch_size: int = 64) -> np.ndarray:
    if not imgs_rgb_u8:
        return np.zeros((0, 2048), dtype=np.float32)
    out = []
    for i in range(0, len(imgs_rgb_u8), batch_size):
        batch_np = np.stack(imgs_rgb_u8[i:i + batch_size], axis=0).astype(np.float32) / 255.0
        batch_t = torch.from_numpy(batch_np).permute(0, 3, 1, 2).to(device)
        pred = inc_model(batch_t)[0]
        if pred.size(2) != 1 or pred.size(3) != 1:
            pred = F.adaptive_avg_pool2d(pred, output_size=(1, 1))
        out.append(pred.squeeze(3).squeeze(2).cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


def compute_fid_from_feats(feats_gen: np.ndarray, feats_gt: np.ndarray) -> float:
    if feats_gen.shape[0] < 2 or feats_gt.shape[0] < 2:
        return float("nan")
    mu_g = np.mean(feats_gen, axis=0)
    sig_g = np.cov(feats_gen, rowvar=False)
    mu_r = np.mean(feats_gt, axis=0)
    sig_r = np.cov(feats_gt, rowvar=False)
    return round(float(calculate_frechet_distance(mu_g, sig_g, mu_r, sig_r)), 4)


def bucket_selectors(rows: list) -> dict:
    sels = {
        "overall_celebvhq": [i for i, r in enumerate(rows) if r["source"] == "celebvhq"],
    }
    for b in BUCKET_ORDER:
        sels[b] = [i for i, r in enumerate(rows) if r["bucket"] == b]
    sels["hdtf_probe7"] = [i for i, r in enumerate(rows) if r["bucket"] == "hdtf_val_ref" and r.get("in_probe_val")]
    sels["hdtf_all"] = [i for i, r in enumerate(rows) if r["bucket"] in ("hdtf_val_ref", "hdtf_holdout")]
    return sels


def evaluate_arm_external(
    arm_name: str,
    entries: list,
    gt_arcface: dict,
    gt_fid_face: list,
    gt_fid_full: list,
    vid_dir: Path,
    det_model,
    rec_model,
    sync_model,
    inc_model,
    eval_cache_dir: Path,
    device: str,
) -> dict:
    cache_p = eval_cache_dir / f"external_{arm_name}.json"
    if cache_p.exists():
        print(f"[{now_iso()}] Reusing cached external eval for {arm_name}: {cache_p}", flush=True)
        return json.loads(cache_p.read_text(encoding="utf-8"))

    t0 = time.time()
    is_gt = (arm_name == "gt_real")
    clip_rows = []
    arm_fid_face_list = []
    arm_fid_full_list = []

    for c_idx, ent in enumerate(entries):
        cid = ent["clip_id"]
        cdir = Path(ent["clip_dir"])
        usable_t = ent["usable_t"]
        meta = np.load(cdir / "meta.npz")
        lms_orig = meta["lms_orig"][:usable_t]
        crop_boxes = meta["crop_boxes"][:usable_t]
        pad = int(meta["pad"])

        frames_bgr = read_clip_frames_bgr(ent, vid_dir=None if is_gt else vid_dir)
        boxes, _, sync_det_rate, sync_fb = detect_kps_and_boxes_det10g(det_model, frames_bgr, lms_orig, step=2)
        sync_res = compute_syncnet_v2(sync_model, frames_bgr, boxes, Path(ent["wav_path"]), device=device)

        sample_idx = np.linspace(0, usable_t - 1, min(16, usable_t), dtype=int).tolist()
        if is_gt:
            csim = 1.0
            csim_det_rate = 1.0
        else:
            feats_gen, csim_det_rate = extract_arcface_embeddings(det_model, rec_model, frames_bgr, lms_orig, sample_idx)
            feats_gt = gt_arcface[cid]
            cos_vals = np.sum(feats_gen * feats_gt, axis=1)
            csim = float(np.mean(cos_vals))

        fid_indices = list(range(0, usable_t, 2))
        if is_gt:
            f_face = gt_fid_face[c_idx]
            f_full = gt_fid_full[c_idx]
        else:
            face_imgs = [crop_face_square_rgb(frames_bgr[t], crop_boxes[t], pad, out_size=256) for t in fid_indices]
            full_imgs = [cv2.resize(cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2RGB), (299, 299), interpolation=cv2.INTER_AREA) for t in fid_indices]
            f_face = extract_inception_feats(inc_model, face_imgs, device=device, batch_size=64)
            f_full = extract_inception_feats(inc_model, full_imgs, device=device, batch_size=64)

        arm_fid_face_list.append(f_face)
        arm_fid_full_list.append(f_full)

        clip_rows.append({
            "clip_id": cid,
            "source": ent["source"],
            "bucket": ent["angle_bucket_p90"],
            "in_probe_val": bool(ent.get("in_probe_val", False)),
            "usable_t": usable_t,
            "lse_c": sync_res["lse_c"],
            "lse_d": sync_res["lse_d"],
            "sync_d0": sync_res["sync_d0"],
            "sync_offset": sync_res["sync_offset"],
            "sync_valid": sync_res["sync_valid"],
            "sync_det_raw_rate": round(sync_det_rate, 4),
            "sync_gt_fallback": sync_fb,
            "csim": csim,
            "csim_det_raw_rate": round(csim_det_rate, 4),
            "fid_n_frames": len(fid_indices),
        })
        if (c_idx + 1) % 50 == 0 or (c_idx + 1) == len(entries):
            print(f"[{now_iso()}]   [external:{arm_name}] {c_idx + 1}/{len(entries)}", flush=True)

    sels = bucket_selectors(clip_rows)

    def summarize_sel(indices: list) -> dict:
        if not indices:
            return {"clips": 0}
        sub = [clip_rows[i] for i in indices]
        lse_cs = [r["lse_c"] for r in sub if r["sync_valid"] and math.isfinite(r["lse_c"])]
        lse_ds = [r["lse_d"] for r in sub if r["sync_valid"] and math.isfinite(r["lse_d"])]
        d0s = [r["sync_d0"] for r in sub if r["sync_valid"] and math.isfinite(r["sync_d0"])]
        csims = [r["csim"] for r in sub if math.isfinite(r["csim"])]
        det_rates = [r["csim_det_raw_rate"] for r in sub]
        s_det_rates = [r["sync_det_raw_rate"] for r in sub]

        if is_gt:
            fid_face_v = 0.0
            fid_full_v = 0.0
            n_fid = int(sum(gt_fid_face[i].shape[0] for i in indices))
        else:
            gf_face = np.concatenate([arm_fid_face_list[i] for i in indices], axis=0)
            rf_face = np.concatenate([gt_fid_face[i] for i in indices], axis=0)
            gf_full = np.concatenate([arm_fid_full_list[i] for i in indices], axis=0)
            rf_full = np.concatenate([gt_fid_full[i] for i in indices], axis=0)
            fid_face_v = compute_fid_from_feats(gf_face, rf_face)
            fid_full_v = compute_fid_from_feats(gf_full, rf_full)
            n_fid = int(gf_face.shape[0])

        return {
            "clips": len(sub),
            "sync_valid_clips": len(lse_cs),
            "lse_c": round(float(np.mean(lse_cs)), 4) if lse_cs else None,
            "lse_d": round(float(np.mean(lse_ds)), 4) if lse_ds else None,
            "sync_d0": round(float(np.mean(d0s)), 4) if d0s else None,
            "csim": round(float(np.mean(csims)), 5) if csims else None,
            "fid_face": fid_face_v,
            "fid_full": fid_full_v,
            "fid_n_frames": n_fid,
            "sync_det_raw_rate": round(float(np.mean(s_det_rates)), 4),
            "csim_det_raw_rate": round(float(np.mean(det_rates)), 4),
        }

    overall_celeb = summarize_sel(sels["overall_celebvhq"])
    by_bucket = {b: summarize_sel(sels[b]) for b in (*BUCKET_ORDER, "hdtf_probe7", "hdtf_all")}
    res = {
        "arm": arm_name,
        "elapsed_seconds": round(time.time() - t0, 3),
        "overall_celebvhq": overall_celeb,
        "by_bucket": by_bucket,
        "per_clip": clip_rows,
    }
    eval_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{now_iso()}] Finished external [{arm_name}] in {res['elapsed_seconds']}s: overall={overall_celeb}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", type=Path, default=Path("data/test_manifest_v1.json"))
    parser.add_argument("--exp-dir", type=Path, default=Path("runs/EXP-20261127-01"))
    parser.add_argument("--syncnet-model", type=Path, default=Path(os.environ.get("SYNCNET_V2_MODEL", "third_party/syncnet_v2/syncnet_v2.model")))
    parser.add_argument("--insightface-root", type=Path, default=Path(os.environ.get("INSIGHTFACE_ROOT", "third_party/insightface")))
    parser.add_argument("--arms", nargs="+", default=[
        "gt_real",
        "wav2lip_256",
        "musetalk_v15",
        "arm0_frozen_orig",
        "pa_lora_full_step0600",
        "pa_lora_full_step1200",
        "ablation_no_frontend_step1200",
        "ablation_no_gate_step1200",
    ])
    parser.add_argument("--clip-ids", type=str, default=None, help="Comma-separated clip_ids")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    entries = load_test_entries(args.manifest_path)
    if args.clip_ids:
        wanted = {x.strip() for x in args.clip_ids.split(",") if x.strip()}
        entries = [e for e in entries if e["clip_id"] in wanted]
    print(f"[{now_iso()}] Loaded {len(entries)} entries on {device} for external eval", flush=True)

    app = FaceAnalysis(
        name="buffalo_l",
        root=str(args.insightface_root),
        allowed_modules=["detection", "recognition"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"],
    )
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_thresh=0.4, det_size=(320, 320))
    det_model = app.models["detection"]
    rec_model = app.models["recognition"]

    sync_model = SyncNetS(num_layers_in_fc_layers=1024).to(device).eval()
    sync_state = torch.load(str(args.syncnet_model), map_location="cpu", weights_only=True)
    sync_model.load_state_dict(sync_state, strict=True)

    inc_model = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    # Precompute GT ArcFace embeddings & GT Inception features once
    t_gt0 = time.time()
    gt_arcface = {}
    gt_fid_face = []
    gt_fid_full = []
    for c_idx, ent in enumerate(entries):
        cid = ent["clip_id"]
        cdir = Path(ent["clip_dir"])
        usable_t = ent["usable_t"]
        meta = np.load(cdir / "meta.npz")
        lms_orig = meta["lms_orig"][:usable_t]
        crop_boxes = meta["crop_boxes"][:usable_t]
        pad = int(meta["pad"])
        frames_bgr = read_clip_frames_bgr(ent, vid_dir=None)

        sample_idx = np.linspace(0, usable_t - 1, min(16, usable_t), dtype=int).tolist()
        feats_gt, _ = extract_arcface_embeddings(det_model, rec_model, frames_bgr, lms_orig, sample_idx)
        gt_arcface[cid] = feats_gt

        fid_indices = list(range(0, usable_t, 2))
        face_imgs = [crop_face_square_rgb(frames_bgr[t], crop_boxes[t], pad, out_size=256) for t in fid_indices]
        full_imgs = [cv2.resize(cv2.cvtColor(frames_bgr[t], cv2.COLOR_BGR2RGB), (299, 299), interpolation=cv2.INTER_AREA) for t in fid_indices]
        gt_fid_face.append(extract_inception_feats(inc_model, face_imgs, device=device, batch_size=64))
        gt_fid_full.append(extract_inception_feats(inc_model, full_imgs, device=device, batch_size=64))
    print(f"[{now_iso()}] Precomputed GT ArcFace & FID features for {len(entries)} clips in {time.time() - t_gt0:.1f}s", flush=True)

    eval_cache_dir = args.exp_dir / "results" / "eval_cache"
    if args.clip_ids:
        eval_cache_dir = eval_cache_dir / "smoke"

    for arm in args.arms:
        vid_dir = args.exp_dir / "videos" / arm
        evaluate_arm_external(
            arm_name=arm,
            entries=entries,
            gt_arcface=gt_arcface,
            gt_fid_face=gt_fid_face,
            gt_fid_full=gt_fid_full,
            vid_dir=vid_dir,
            det_model=det_model,
            rec_model=rec_model,
            sync_model=sync_model,
            inc_model=inc_model,
            eval_cache_dir=eval_cache_dir,
            device=device,
        )

    del app, sync_model, inc_model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
