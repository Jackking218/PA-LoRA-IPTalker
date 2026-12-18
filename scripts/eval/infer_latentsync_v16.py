#!/usr/bin/env python3
"""Official LatentSync 1.6 (ByteDance 2025) zero-training inference runner for EXP-20261218-01.

Faithfully follows bytedance/LatentSync (configs/unet/stage2_512.yaml, latentsync_unet.pt,
stabilityai/sd-vae-ft-mse, whisper/tiny.pt, 20 DDIM steps, guidance_scale=1.5, DeepCache, seed=1247).

Transparency & zero-drop guarantee on extreme yaw:
- Every frame is first processed with official InsightFace FaceDetector (threshold=0.5).
- Exact per-frame native detection hit rate is logged.
- If a frame misses threshold=0.5 (common on >50 deg profiles where stock LatentSync raises
  RuntimeError and aborts the clip), we apply a strict ordered fallback:
    1) InsightFace low-threshold retry (threshold=0.1);
    2) Temporal linear interpolation of 3-point landmarks (left eyebrow, right eyebrow, nose)
       from valid detected frames in the same clip (matching MuseTalk/Wav2Lip fallback protocol);
    3) If an entire clip yields 0 InsightFace hits even at threshold=0.1, map the clip's
       precomputed MediaPipe 478-pt eyebrow/nose landmarks to the exact same 3 affine points.
- Output frame count matches exact `usable_t` (no video looping on longer cross-audio tracks),
  and muxed MP4 matches the exact Stage-4 evaluation contract (25 fps, libx264 crf 16, aac 128k).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from einops import rearrange
from omegaconf import OmegaConf
from torchvision import transforms

LATENTSYNC_REPO = Path(os.environ.get("LATENTSYNC_DIR", "third_party/LatentSync"))
os.chdir(str(LATENTSYNC_REPO))
if str(LATENTSYNC_REPO) not in sys.path:
    sys.path.insert(0, str(LATENTSYNC_REPO))

from DeepCache import DeepCacheSDHelper  # noqa: E402
from accelerate.utils import set_seed  # noqa: E402
from diffusers import AutoencoderKL, DDIMScheduler  # noqa: E402
from latentsync.models.unet import UNet3DConditionModel  # noqa: E402
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline  # noqa: E402
from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask  # noqa: E402
from latentsync.whisper.audio2feature import Audio2Feature  # noqa: E402

TZ_SH = timezone(timedelta(hours=8))

# MediaPipe 478-pt eyebrow & nose indices matching InsightFace 106-pt semantic centers
# InsightFace: left_eye_brow=[43,48,49,51,50], right_eye_brow=[101..105], nose=[74,77,83,86]
# Note: In image coordinates, viewer-left eyebrow is smaller x; we sort the two eyebrow centers
# by x so left/right ordering is invariant to face orientation.
MP_EYEBROW_A = [70, 63, 105, 66, 107]
MP_EYEBROW_B = [336, 296, 334, 293, 300]
MP_NOSE = [197, 195, 5, 4]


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
    _, err = proc.communicate(input=raw_bytes, timeout=180)
    if proc.returncode != 0:
        if tmp_raw.exists():
            tmp_raw.unlink()
        raise RuntimeError(f"ffmpeg mux failed for {out_mp4}: {err.decode('utf-8', errors='ignore')}")
    tmp_raw.replace(out_mp4)


def landmarks3_from_insightface(lmk106: np.ndarray) -> np.ndarray:
    pt_left = np.mean(lmk106[[43, 48, 49, 51, 50]], axis=0)
    pt_right = np.mean(lmk106[101:106], axis=0)
    pt_nose = np.mean(lmk106[[74, 77, 83, 86]], axis=0)
    return np.stack([pt_left, pt_right, pt_nose], axis=0).astype(np.float64)


def landmarks3_from_mediapipe(lms_orig_t: np.ndarray) -> np.ndarray:
    pt_a = np.mean(lms_orig_t[MP_EYEBROW_A], axis=0)
    pt_b = np.mean(lms_orig_t[MP_EYEBROW_B], axis=0)
    if pt_a[0] <= pt_b[0]:
        pt_left, pt_right = pt_a, pt_b
    else:
        pt_left, pt_right = pt_b, pt_a
    pt_nose = np.mean(lms_orig_t[MP_NOSE], axis=0)
    return np.stack([pt_left, pt_right, pt_nose], axis=0).astype(np.float64)


def affine_transform_clip_with_telemetry(
    image_processor: ImageProcessor,
    frames_rgb: np.ndarray,
    lms_orig: np.ndarray,
) -> tuple[torch.Tensor, list, list, dict]:
    """Run official InsightFace affine_transform per frame with ordered fallback telemetry."""
    T = len(frames_rgb)
    raw_lmk3 = np.full((T, 3, 2), np.nan, dtype=np.float64)
    native_hits = 0
    low_thresh_hits = 0

    for t in range(T):
        fr = frames_rgb[t]
        bbox, lmk106 = image_processor.face_detector(fr, threshold=0.5)
        if bbox is not None and lmk106 is not None:
            raw_lmk3[t] = landmarks3_from_insightface(lmk106)
            native_hits += 1
            continue
        bbox2, lmk106_2 = image_processor.face_detector(fr, threshold=0.1)
        if bbox2 is not None and lmk106_2 is not None:
            raw_lmk3[t] = landmarks3_from_insightface(lmk106_2)
            low_thresh_hits += 1

    valid = np.isfinite(raw_lmk3).all(axis=(1, 2))
    interp_frames = 0
    mp_fallback_clip = False

    if valid.any():
        if not valid.all():
            idx_all = np.arange(T)
            idx_good = np.flatnonzero(valid)
            interp_frames = int(T - len(idx_good))
            for p in range(3):
                for c in range(2):
                    raw_lmk3[:, p, c] = np.interp(idx_all, idx_good, raw_lmk3[idx_good, p, c])
    else:
        mp_fallback_clip = True
        for t in range(T):
            raw_lmk3[t] = landmarks3_from_mediapipe(lms_orig[t])

    # Reset AlignRestore smoothing bias between clips!
    image_processor.restorer.p_bias = None

    faces, boxes, affine_matrices = [], [], []
    res = image_processor.resolution
    for t in range(T):
        lmk3_round = np.round(raw_lmk3[t])
        face, affine_matrix = image_processor.restorer.align_warp_face(
            frames_rgb[t].copy(), landmarks3=lmk3_round, smooth=True
        )
        box = [0, 0, face.shape[1], face.shape[0]]
        face = cv2.resize(face, (res, res), interpolation=cv2.INTER_LANCZOS4)
        face_t = rearrange(torch.from_numpy(face), "h w c -> c h w")
        faces.append(face_t)
        boxes.append(box)
        affine_matrices.append(affine_matrix)

    telemetry = {
        "native_hits": native_hits,
        "native_hit_rate": round(native_hits / max(1, T), 5),
        "native_would_crash": bool(native_hits < T),
        "low_thresh_hits": low_thresh_hits,
        "interp_frames": interp_frames,
        "mp_fallback_clip": mp_fallback_clip,
    }
    return torch.stack(faces), boxes, affine_matrices, telemetry


@torch.no_grad()
def run_latentsync_clip(
    pipeline: LipsyncPipeline,
    image_processor: ImageProcessor,
    frames_rgb: np.ndarray,
    lms_orig: np.ndarray,
    wav_path: Path,
    num_frames: int,
    resolution: int,
    num_inference_steps: int,
    guidance_scale: float,
    weight_dtype: torch.dtype,
    seed: int,
) -> tuple[np.ndarray, dict]:
    device = pipeline._execution_device
    T = len(frames_rgb)

    set_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)

    do_cfg = guidance_scale > 1.0
    pipeline.scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = pipeline.scheduler.timesteps
    extra_step_kwargs = pipeline.prepare_extra_step_kwargs(generator, eta=0.0)

    whisper_feature = pipeline.audio_encoder.audio2feat(str(wav_path))
    whisper_chunks = pipeline.audio_encoder.feature2chunks(feature_array=whisper_feature, fps=25)
    # Match exact usable_t frames (truncate longer cross-audio tracks; edge-pad if 1-2 frames short)
    if len(whisper_chunks) >= T:
        whisper_chunks = whisper_chunks[:T]
    else:
        whisper_chunks = list(whisper_chunks) + [whisper_chunks[-1]] * (T - len(whisper_chunks))

    faces, boxes, affine_matrices, telemetry = affine_transform_clip_with_telemetry(
        image_processor, frames_rgb, lms_orig
    )

    num_channels_latents = pipeline.vae.config.latent_channels
    all_latents = pipeline.prepare_latents(
        T, num_channels_latents, resolution, resolution, weight_dtype, device, generator
    )

    synced_chunks = []
    num_inferences = math.ceil(T / num_frames)
    for i in range(num_inferences):
        s, e = i * num_frames, min(T, (i + 1) * num_frames)
        if pipeline.unet.add_audio_layer:
            audio_embeds = torch.stack(whisper_chunks[s:e]).to(device, dtype=weight_dtype)
            if do_cfg:
                audio_embeds = torch.cat([torch.zeros_like(audio_embeds), audio_embeds])
        else:
            audio_embeds = None

        inference_faces = faces[s:e]
        latents = all_latents[:, :, s:e]
        ref_pixel_values, masked_pixel_values, masks = image_processor.prepare_masks_and_masked_images(
            inference_faces, affine_transform=False
        )
        mask_latents, masked_image_latents = pipeline.prepare_mask_latents(
            masks, masked_pixel_values, resolution, resolution, weight_dtype, device, generator, do_cfg
        )
        ref_latents = pipeline.prepare_image_latents(
            ref_pixel_values, device, weight_dtype, generator, do_cfg
        )

        # Reset DeepCache per-trajectory cache without wiping function_dict
        if hasattr(pipeline, "_deepcache_helper") and pipeline._deepcache_helper is not None:
            pipeline._deepcache_helper.cur_timestep = 0
            pipeline._deepcache_helper.start_timestep = None
            pipeline._deepcache_helper.cached_output = {}

        for t_step in timesteps:
            unet_input = torch.cat([latents] * 2) if do_cfg else latents
            unet_input = pipeline.scheduler.scale_model_input(unet_input, t_step)
            unet_input = torch.cat([unet_input, mask_latents, masked_image_latents, ref_latents], dim=1)

            noise_pred = pipeline.unet(unet_input, t_step, encoder_hidden_states=audio_embeds).sample
            if do_cfg:
                noise_pred_uncond, noise_pred_audio = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_audio - noise_pred_uncond)
            latents = pipeline.scheduler.step(noise_pred, t_step, latents, **extra_step_kwargs).prev_sample

        decoded_latents = pipeline.decode_latents(latents)
        decoded_latents = pipeline.paste_surrounding_pixels_back(
            decoded_latents, ref_pixel_values, 1 - masks, device, weight_dtype
        )
        synced_chunks.append(decoded_latents)

    synced_faces = torch.cat(synced_chunks, dim=0)
    out_frames_rgb = []
    for idx, face in enumerate(synced_faces):
        x1, y1, x2, y2 = boxes[idx]
        face_r = torchvision.transforms.functional.resize(
            face, size=(int(y2 - y1), int(x2 - x1)),
            interpolation=transforms.InterpolationMode.BICUBIC, antialias=True,
        )
        out_fr = image_processor.restorer.restore_img(frames_rgb[idx], face_r, affine_matrices[idx])
        out_frames_rgb.append(out_fr)
    return np.stack(out_frames_rgb, axis=0), telemetry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--stats-path", type=Path, required=True)
    parser.add_argument("--config-path", type=str, default="configs/unet/stage2_512.yaml")
    parser.add_argument("--ckpt-path", type=str, default="checkpoints/latentsync_unet.pt")
    parser.add_argument("--vae-path", type=str, default=os.environ.get("SD_VAE_DIR", "third_party/sd-vae-ft-mse"))
    parser.add_argument("--inference-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=1247)
    parser.add_argument("--disable-deepcache", action="store_true")
    parser.add_argument("--buckets", type=str, default=None, help="Comma-separated angle_bucket_p90 filter")
    parser.add_argument("--clip-ids", type=str, default=None)
    parser.add_argument("--max-new", type=int, default=0, help="Stop cleanly after N new clips (0=unlimited)")
    args = parser.parse_args()

    t0 = time.time()
    entries = load_test_entries(args.manifest_path)
    if args.buckets:
        bset = {x.strip() for x in args.buckets.split(",") if x.strip()}
        entries = [e for e in entries if e.get("angle_bucket_p90") in bset]
    if args.clip_ids:
        wanted = {x.strip() for x in args.clip_ids.split(",") if x.strip()}
        entries = [e for e in entries if e["clip_id"] in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.stats_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing stats if resuming incrementally (e.g. Wave 1 -> Wave 2)
    per_clip = {}
    if args.stats_path.exists():
        try:
            old = json.loads(args.stats_path.read_text(encoding="utf-8"))
            per_clip.update(old.get("per_clip", {}))
        except Exception:
            pass

    config = OmegaConf.load(args.config_path)
    dtype = torch.float16
    resolution = int(config.data.resolution)
    num_frames = int(config.data.num_frames)

    # Check if all requested clips are already generated before loading heavy diffusion weights
    pending = [e for e in entries if not check_valid_mp4(args.out_dir / f"{e['clip_id']}.mp4", int(e["usable_t"]))]
    if not pending:
        print(f"[{now_iso()}] [latentsync_v16] All {len(entries)} clips already valid, skipping load.", flush=True)
        return

    print(f"[{now_iso()}] [latentsync_v16] Loading LatentSync 1.6 (res={resolution}, steps={args.inference_steps}, cfg={args.guidance_scale}, pending={len(pending)}/{len(entries)})...", flush=True)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    scheduler = DDIMScheduler.from_pretrained("configs")
    whisper_model_path = "checkpoints/whisper/tiny.pt" if int(config.model.cross_attention_dim) == 384 else "checkpoints/whisper/small.pt"
    audio_encoder = Audio2Feature(
        model_path=whisper_model_path,
        device="cuda",
        num_frames=num_frames,
        audio_feat_length=config.data.audio_feat_length,
    )
    vae = AutoencoderKL.from_pretrained(args.vae_path, torch_dtype=dtype, local_files_only=True)
    vae.enable_slicing()
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0

    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(config.model),
        args.ckpt_path,
        device="cpu",
    )
    unet = unet.to(dtype=dtype)
    unet_params = sum(p.numel() for p in unet.parameters())

    pipeline = LipsyncPipeline(
        vae=vae, audio_encoder=audio_encoder, unet=unet, scheduler=scheduler
    ).to("cuda")
    pipeline.unet.eval()

    helper = None
    if not args.disable_deepcache:
        helper = DeepCacheSDHelper(pipe=pipeline)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()
    pipeline._deepcache_helper = helper

    mask_image = load_fixed_mask(resolution, config.data.mask_image_path)
    image_processor = ImageProcessor(resolution, device="cuda", mask_image=mask_image)

    torch.cuda.reset_peak_memory_stats()
    generated_new = 0
    reused = 0

    for c_idx, ent in enumerate(entries):
        cid = ent["clip_id"]
        cdir = Path(ent["clip_dir"])
        usable_t = int(ent["usable_t"])
        out_mp4 = args.out_dir / f"{cid}.mp4"
        if check_valid_mp4(out_mp4, usable_t):
            reused += 1
            if cid not in per_clip:
                per_clip[cid] = {"usable_t": usable_t, "reused": True}
            continue

        c_t0 = time.time()
        with np.load(cdir / "meta.npz") as meta:
            lms_orig = meta["lms_orig"][:usable_t].copy()
        frames_rgb = np.stack([
            cv2.cvtColor(cv2.imread(str(cdir / "frames_full" / f"{t:06d}.jpg")), cv2.COLOR_BGR2RGB)
            for t in range(usable_t)
        ], axis=0)
        wav_path = Path(ent["wav_path"]) if ent.get("wav_path") else (cdir / "audio_16k.wav")

        out_rgb, telem = run_latentsync_clip(
            pipeline=pipeline,
            image_processor=image_processor,
            frames_rgb=frames_rgb,
            lms_orig=lms_orig,
            wav_path=wav_path,
            num_frames=num_frames,
            resolution=resolution,
            num_inference_steps=args.inference_steps,
            guidance_scale=args.guidance_scale,
            weight_dtype=dtype,
            seed=args.seed,
        )
        out_bgr = [cv2.cvtColor(out_rgb[t], cv2.COLOR_RGB2BGR) for t in range(usable_t)]
        write_mp4_with_audio(out_bgr, wav_path, out_mp4, fps=25)

        elapsed = time.time() - c_t0
        generated_new += 1
        per_clip[cid] = {
            "usable_t": usable_t,
            "bucket": ent.get("angle_bucket_p90"),
            "total_sec": round(elapsed, 3),
            "fps": round(usable_t / max(1e-6, elapsed), 3),
            **telem,
        }
        gc.collect()
        torch.cuda.empty_cache()

        hit_limit = args.max_new > 0 and generated_new >= args.max_new
        # Flush stats incrementally every 5 clips or at chunk/batch end
        if generated_new % 5 == 0 or (c_idx + 1) == len(entries) or hit_limit:
            peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            # Aggregate telemetry over all recorded clips
            rec_vals = [v for v in per_clip.values() if "native_hits" in v]
            tot_f = sum(int(v["usable_t"]) for v in rec_vals)
            tot_nat = sum(int(v["native_hits"]) for v in rec_vals)
            tot_low = sum(int(v["low_thresh_hits"]) for v in rec_vals)
            tot_int = sum(int(v["interp_frames"]) for v in rec_vals)
            tot_sec = sum(float(v["total_sec"]) for v in rec_vals)
            crash_clips = sum(1 for v in rec_vals if v.get("native_would_crash"))
            mp_clips = sum(1 for v in rec_vals if v.get("mp_fallback_clip"))
            stats = {
                "arm": "latentsync_v16",
                "generated_at": now_iso(),
                "manifest_path": str(args.manifest_path),
                "config_path": args.config_path,
                "ckpt_path": args.ckpt_path,
                "unet_params": int(unet_params),
                "inference_steps": args.inference_steps,
                "guidance_scale": args.guidance_scale,
                "deepcache": not args.disable_deepcache,
                "seed": args.seed,
                "recorded_clips": len(per_clip),
                "telemetry_clips": len(rec_vals),
                "total_frames_measured": tot_f,
                "native_face_hit_rate": round(tot_nat / max(1, tot_f), 5),
                "native_would_crash_clips": crash_clips,
                "low_thresh_fallback_frames": tot_low,
                "interp_fallback_frames": tot_int,
                "mp_fallback_clips": mp_clips,
                "mean_sec_per_clip": round(tot_sec / max(1, len(rec_vals)), 3),
                "mean_fps": round(tot_f / max(1e-6, tot_sec), 3),
                "peak_vram_mib": peak_mib,
                "per_clip": per_clip,
            }
            args.stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[{now_iso()}] [latentsync_v16] {c_idx + 1}/{len(entries)} "
                f"(new={generated_new}, reused={reused}, last={cid} {usable_t}f in {elapsed:.1f}s "
                f"[{usable_t/max(1e-6,elapsed):.2f} fps], nat_hit={telem['native_hit_rate']:.3f}, "
                f"vram={peak_mib:.0f}MiB)",
                flush=True,
            )
        if hit_limit:
            print(f"[{now_iso()}] [latentsync_v16] Reached --max-new={args.max_new}, exiting cleanly for process refresh.", flush=True)
            break

    print(f"[{now_iso()}] [latentsync_v16] BATCH_DONE in {time.time() - t0:.1f}s (new={generated_new}, reused={reused})", flush=True)
    del pipeline, unet, vae, audio_encoder, image_processor
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
