#!/usr/bin/env python3
"""Official DINet (AAAI 2023) zero-training inference runner for EXP-20261218-01.

Faithfully follows MRzzm/DINet inference.py:
- Checkpoint: clip_training_DINet_256mouth.pth (DINet(3, 15, 29), strict=True)
- Crop geometry: 320x416 (mouth_region_size=256) via reflection-padded crop_boxes
  (preventing out-of-bounds crashes on tightly framed 512x512 CelebV-HQ clips, matching IPTalker Orig)
- Mask: official fixed rectangular zero mask [128:384, 32:288, :] = 0
- References: 5 randomly sampled frames per clip (deterministic seed=456)
- Audio: 5-frame DeepSpeech window [1, 29, 5] edge-padded by (2, 2)
- Paste-back: official top 3*r region replacement on reflection-padded frame, then unpad
"""

from __future__ import annotations

import os
import argparse
import gc
import json
import random
import subprocess
import sys
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch

DINET_REPO = Path(os.environ.get("DINET_DIR", "third_party/DINet"))
if str(DINET_REPO) not in sys.path:
    sys.path.insert(0, str(DINET_REPO))

from models.DINet import DINet  # noqa: E402

TZ_SH = timezone(timedelta(hours=8))


def now_iso() -> str:
    return datetime.now(TZ_SH).isoformat(timespec="seconds")


def load_test_entries(manifest_path: Path) -> list[dict]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = []
    for item in man["test_ok"]:
        cdir = Path(item["clip_dir"])
        with np.load(cdir / "meta.npz") as meta:
            ds_len = int(np.load(Path(item["ds_npy_path"])).shape[0])
            usable_t = min(int(meta["lms_crop"].shape[0]), ds_len, int(meta["yaws"].shape[0]))
        if usable_t < 12:
            continue
        ent = dict(item)
        ent["usable_t"] = usable_t
        entries.append(ent)
    return entries


def check_valid_mp4(mp4_path: Path, expected_frames: int) -> bool:
    if not mp4_path.exists() or mp4_path.stat().st_size < 1024:
        return False
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return False
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return abs(n - expected_frames) <= 1


def write_mp4_with_audio(frames_bgr: list[np.ndarray], wav_path: Path, out_mp4: Path, fps: int = 25) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp_raw = out_mp4.with_suffix(".raw.mp4")
    h, w = frames_bgr[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-frames:v", str(len(frames_bgr)),
        str(tmp_raw),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_bytes = b"".join(np.ascontiguousarray(fr).tobytes() for fr in frames_bgr)
    _, err = proc.communicate(input=raw_bytes, timeout=120)
    if proc.returncode != 0:
        if tmp_raw.exists():
            tmp_raw.unlink()
        raise RuntimeError(f"ffmpeg mux failed for {out_mp4}: {err.decode('utf-8', errors='ignore')}")
    tmp_raw.replace(out_mp4)


def pick_five_refs_dinet(usable_t: int, rng: random.Random) -> list[int]:
    if usable_t >= 5:
        return rng.sample(range(usable_t), 5)
    return [rng.randrange(usable_t) for _ in range(5)]


def paste_back_dinet_official(
    full_bgr: np.ndarray,
    gen_rgb_u8: np.ndarray,
    crop_box: np.ndarray,
    pad: int,
) -> tuple[np.ndarray, bool]:
    """Exact DINet official paste-back (top 3*r of 3.25*r crop) with reflection-pad safety."""
    h, w = full_bgr.shape[:2]
    x0, y0, x1, y1, r = [int(v) for v in crop_box]
    cw, ch = x1 - x0, y1 - y0
    # Check whether unpadded original coordinates would be out of bounds
    ox0, oy0, ox1, oy1 = x0 - pad, y0 - pad, x1 - pad, y1 - pad
    would_oob = (ox0 < 0) or (oy0 < 0) or (ox1 > w) or (oy1 > h)

    padded = cv2.copyMakeBorder(full_bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    gen_bgr = cv2.resize(cv2.cvtColor(gen_rgb_u8, cv2.COLOR_RGB2BGR), (cw, ch), interpolation=cv2.INTER_LINEAR)
    paste_h = min(ch, int(3 * r))
    padded[y0 : y0 + paste_h, x0:x1, :] = gen_bgr[:paste_h, :, :]
    return padded[pad : pad + h, pad : pad + w, :].copy(), would_oob


def load_dinet_model(ckpt_path: Path, device: torch.device) -> DINet:
    model = DINet(3, 15, 29).to(device)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    sd = ckpt["state_dict"]["net_g"] if "state_dict" in ckpt and "net_g" in ckpt["state_dict"] else ckpt
    clean_sd = OrderedDict()
    for k, v in sd.items():
        clean_sd[k[7:] if k.startswith("module.") else k] = v
    model.load_state_dict(clean_sd, strict=True)
    model.eval()
    return model


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stats-path", type=Path, required=True)
    parser.add_argument(
        "--ckpt-path",
        type=Path,
        default=Path("weights/dinet/clip_training_DINet_256mouth.pth"),
    )
    parser.add_argument("--eval-bs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=456)
    parser.add_argument("--clip-ids", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    entries = load_test_entries(args.manifest_path)
    if args.clip_ids:
        wanted = {x.strip() for x in args.clip_ids.split(",") if x.strip()}
        entries = [e for e in entries if e["clip_id"] in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stats_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_dinet_model(args.ckpt_path, device)
    total_params = sum(p.numel() for p in model.parameters())

    torch.cuda.reset_peak_memory_stats()
    per_clip = {}
    generated_new = 0
    reused = 0
    total_frames = 0
    total_oob_frames = 0
    total_model_sec = 0.0

    for c_idx, ent in enumerate(entries):
        cid = ent["clip_id"]
        cdir = Path(ent["clip_dir"])
        usable_t = int(ent["usable_t"])
        out_mp4 = args.out_dir / f"{cid}.mp4"
        if check_valid_mp4(out_mp4, usable_t):
            reused += 1
            per_clip[cid] = {"usable_t": usable_t, "reused": True}
            continue

        c_t0 = time.time()
        with np.load(cdir / "meta.npz") as meta:
            crop_boxes = meta["crop_boxes"][:usable_t].copy()
            pad = int(meta["pad"])
        ds = np.load(Path(ent["ds_npy_path"]))[:usable_t].astype(np.float32)
        ds_pad = np.pad(ds, ((2, 2), (0, 0)), mode="edge")

        crops_rgb = [
            cv2.cvtColor(cv2.imread(str(cdir / "face_crops" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB)
            for t in range(usable_t)
        ]
        frames_full_bgr = [
            cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg"))
            for t in range(usable_t)
        ]

        # Deterministic per-clip seed matching IPTalker baseline hygiene
        clip_seed = args.seed + (sum(ord(ch) for ch in cid) % 100000)
        rng = random.Random(clip_seed)
        ref_indices = pick_five_refs_dinet(usable_t, rng)
        ref_concat = np.concatenate([crops_rgb[idx].astype(np.float32) / 255.0 for idx in ref_indices], axis=2)
        ref_tensor_1 = torch.from_numpy(ref_concat).permute(2, 0, 1).unsqueeze(0).float().to(device)

        gen_rgb_list: list[np.ndarray] = []
        m_t0 = time.time()
        for b0 in range(0, usable_t, args.eval_bs):
            b1 = min(usable_t, b0 + args.eval_bs)
            cur_bs = b1 - b0
            src_batch = np.stack([crops_rgb[t].astype(np.float32) / 255.0 for t in range(b0, b1)], axis=0)
            # Official DINet fixed mouth mask: [128:384, 32:288, :] = 0
            src_batch[:, 128:384, 32:288, :] = 0.0
            src_t = torch.from_numpy(src_batch).permute(0, 3, 1, 2).float().to(device)
            ref_t = ref_tensor_1.expand(cur_bs, -1, -1, -1).contiguous()
            ds_win = np.stack([ds_pad[t : t + 5, :].T for t in range(b0, b1)], axis=0)  # (B, 29, 5)
            ds_t = torch.from_numpy(ds_win).float().to(device)

            pred = model(src_t, ref_t, ds_t)
            pred_np = np.clip(np.rint(pred.permute(0, 2, 3, 1).cpu().numpy() * 255.0), 0, 255).astype(np.uint8)
            for k in range(cur_bs):
                gen_rgb_list.append(pred_np[k])
        torch.cuda.synchronize()
        m_sec = time.time() - m_t0
        total_model_sec += m_sec

        out_frames_bgr = []
        clip_oob = 0
        for t in range(usable_t):
            pasted, is_oob = paste_back_dinet_official(frames_full_bgr[t], gen_rgb_list[t], crop_boxes[t], pad)
            out_frames_bgr.append(pasted)
            if is_oob:
                clip_oob += 1

        wav_path = Path(ent["wav_path"]) if ent.get("wav_path") else (cdir / "audio_16k.wav")
        write_mp4_with_audio(out_frames_bgr, wav_path, out_mp4, fps=25)

        elapsed = time.time() - c_t0
        generated_new += 1
        total_frames += usable_t
        total_oob_frames += clip_oob
        per_clip[cid] = {
            "usable_t": usable_t,
            "ref_indices": ref_indices,
            "native_oob_frames": clip_oob,
            "model_sec": round(m_sec, 4),
            "total_sec": round(elapsed, 4),
        }
        if (c_idx + 1) % 20 == 0 or (c_idx + 1) == len(entries):
            print(
                f"[{now_iso()}] [dinet_256] {c_idx + 1}/{len(entries)} clips "
                f"(new={generated_new}, reused={reused}, last={cid} {usable_t}f in {elapsed:.2f}s)",
                flush=True,
            )

    peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    stats = {
        "arm": "dinet_256",
        "generated_at": now_iso(),
        "manifest_path": str(args.manifest_path),
        "ckpt_path": str(args.ckpt_path),
        "total_params": int(total_params),
        "completed_clips": len(entries),
        "generated_new": generated_new,
        "reused": reused,
        "total_new_frames": total_frames,
        "native_oob_frames": total_oob_frames,
        "native_oob_rate": round(total_oob_frames / max(1, total_frames), 5),
        "model_fps": round(total_frames / max(1e-6, total_model_sec), 2) if total_frames else None,
        "total_wall_sec": round(time.time() - t0, 2),
        "peak_vram_mib": peak_mib,
        "per_clip": per_clip,
    }
    args.stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{now_iso()}] [dinet_256] DONE: {len(entries)} clips, wall={stats['total_wall_sec']}s, peak_vram={peak_mib} MiB, model_fps={stats['model_fps']}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
