# PA-LoRA-IPTalker

Official code, source-isolated split manifests, double-blind MOS evaluation kit, anonymized $N=10$ human rating logs, and float32 warmup-EMA LoRA checkpoints for:

> **Geometry-Coupled Alignment and Dual-Gated Low-Rank Adaptation for Large-Yaw Audio-Driven Video Lip Synchronization**

<p align="center">
  <img src="assets/fig1_framework_overview.png" width="96%" alt="PA-LoRA-IPTalker Architecture Overview" />
</p>

## Overview

Audio-driven motion-warping lip synchronization degrades severely when speakers turn past $30^\circ$ yaw because frontal preprocessing assumptions (unpadded cropping, fixed central mouth slicing, symmetric convex-hull masking) interact with micro-batch normalization drift and cross-pose fine-tuning interference.

**PA-LoRA-IPTalker** addresses these bottlenecks on top of the frozen [IPTalker](https://github.com/alunaticat/IPTalker) generator using two deterministic $C^1$-smooth smoothstep gates driven by a calibrated 7-point rigid upper-face PnP yaw estimator and cheek luminance:

- **Geometry-coupled frontend (`palora/frontend_v2.py`)**: reflection-padded cropping, roll-aligned lip-preserving Contour-Preserving Asymmetric Masking (**CPAM**, 0.0% profile lip clipping), target-coupled Pose-Adaptive Reference Mouth Alignment (**PARA**, 0/123 frontal reference leakage), signed-yaw/CIE-Lab dynamic reference bank, and local feathered jaw/mouth compositing.
- **Audio-frozen dual-branch internal LoRA (`palora/model_v2.py`)**: keeps all 30.7M base weights, 48 `SynchronizedBatchNorm` buffers, 17 `spectral_norm` states, and the 8-layer `audio_encoder` locked; adapts 133 pose-structural layers ($r=8$, gated by $g_{\mathrm{pose}}$), 27 appearance layers ($r=4$, gated by $g_{\mathrm{app}}$), and a zero-initialized explicit mask channel (`Mask4`, 3.1K params), totaling **1,562,031 trainable parameters (5.095%)**.
- **Exact runtime frontal bypass**: on bright near-frontal frames ($|\psi_t| \le 12^\circ$, $L_t \ge 75$), both gates drop to zero and short-circuit all LoRA branches at runtime, keeping native studio accuracy at **98.8%** of frozen IPTalker throughput (**26.24 fps** at BS=8 on RTX 3090).

## Key Results

### Extreme-Yaw-60 ($|\mathrm{yaw}| > 45^\circ$, $n=60$, 49 sources) & Cross-Audio-40 ($n=40$)

| Method | Regime | Extreme-Yaw-60 $\mathrm{FID}_{\mathrm{face}}\downarrow$ | Extreme-Yaw-60 $\mathrm{LMD}_{\mathrm{norm}}\downarrow$ | Extreme-Yaw-60 LSE-C $\uparrow$ | Cross-Audio-40 LSE-C $\uparrow$ | Cross-Audio-40 $\mathrm{FID}_{\mathrm{face}}\downarrow$ | Throughput (RTX 3090) |
|---|---|---:|---:|---:|---:|---:|---:|
| DINet (AAAI'23) | 1-step warping | 62.57 | 0.02193 | 1.918 | 2.992 | 53.53 | 42.2 fps |
| IPTalker Orig (Frozen) | 1-step warping | 19.18 | 0.01660 | 2.711 | 2.711 | 17.13 | 26.6 fps |
| MuseTalk v1.5 | 1-step VAE inpaint | 10.52 | 0.01396 | 2.737 | 2.470 | 12.60 | — |
| Wav2Lip-256 | 1-step pixel inpaint | 10.32 | **0.01135** | **3.900** | **4.468** | **8.20** | — |
| **PA-LoRA-IPTalker (Ours, 3-seed)** | **1-step warping + LoRA** | **8.75 ± 0.09** | 0.01262 ± 0.00019 | 3.161 ± 0.066 | 3.339 | 9.81 | **16.6–26.2 fps** |
| *LatentSync 1.6 (20-step, 1.27B UNet)* | *Offline diffusion* | *6.45* | *0.00782* | *4.337* | *6.160* | *7.64* | *1.48–1.50 fps* |

### Double-Blind Human Evaluation (MOS, $N=10$ Independent External Raters, 960 Video Ratings)

- Pooled inter-rater reliability: $\mathrm{ICC}(2,1) = 0.782$, $\mathrm{ICC}(2,10) = 0.973$, Krippendorff's $\alpha = 0.781$.
- Overall ($n=24$): **PA-LoRA-IPTalker ranks #1 among single-step systems in Visual Naturalness (3.78)** ($p=0.00018$ vs. Wav2Lip-256; $p=0.033$ vs. IPTalker Orig) and **Identity Fidelity (4.20)** ($p=0.0495$ vs. both).

## Repository Structure

```text
PA-LoRA-IPTalker/
├── assets/                   # Architecture schematic (Fig. 1)
├── checkpoints/              # 3-seed float32 warmup-EMA LoRA+Mask4 checkpoints (~6.3 MB each) & SHA256SUMS.txt
├── manifests/                # Source-isolated CelebV-HQ & HDTF split manifests, Cross-Audio-40, strata tags
├── mos_blind_eval/           # 24-question HTML5 blind rating UI, arm key, anonymized N=10 logs, summary JSON
├── palora/                   # Core frontend (PARA/CPAM/PnP), dual-gated LoRA model, training, eval, speed bench
├── results/                  # Precomputed multi-seed, ablation, threshold-sensitivity, and baseline JSON/MD summaries
├── scripts/
│   ├── data/                 # Frontend geometric audit & active-speech dataset curation scripts
│   ├── eval/                 # Stage-1 frontend ablation, cross-audio, DINet/LatentSync wrappers & aggregators
│   └── figures/              # Standalone scripts to reproduce MOS statistics and paper plots
├── LICENSE
└── requirements.txt
```

## Setup & Prerequisites

1. **Create environment and install dependencies**:
   ```bash
   conda create -n palora python=3.9 -y
   conda activate palora
   pip install -r requirements.txt
   ```
2. **Clone upstream IPTalker and obtain official base weights** (not redistributed in this repository):
   ```bash
   mkdir -p third_party weights
   git clone https://github.com/alunaticat/IPTalker.git third_party/IPTalker
   export IPTALKER_DIR=$(pwd)/third_party/IPTalker
   ```
   Download the official pretrained IPTalker generator/discriminator weights and `syncnet_256mouth.pth` from the upstream [IPTalker repository](https://github.com/alunaticat/IPTalker) into `weights/`.
3. **Datasets**: Obtain [CelebV-HQ](https://celebv-hq.github.io/) and [HDTF](https://github.com/MRzzm/HDTF) under their respective academic licenses, and align clip IDs against `manifests/splits_v1.json`, `manifests/train_clean_v2_final_manifest.json`, `manifests/gt45_ext_manifest_v1.json`, and `manifests/cross_audio_40.json`.

## Released Checkpoints

All three random-seed warmup-EMA checkpoints (step 1,200; 1,562,031 float32 parameters; $\Delta_{\mathrm{backbone}} = 0.0$, $\Delta_{\mathrm{BN}} = 0.0$) are stored in `checkpoints/`:

| File | Seed | Size | SHA-256 |
|---|---:|---:|---|
| `checkpoints/pa_lora_iptalker_s456_ema.pth` | 456 (default) | 6.36 MB | `8040cb3d4b89b47f2648eaa2ec470f622f33344a905df2173b5609fd1242fb66` |
| `checkpoints/pa_lora_iptalker_s1024_ema.pth` | 1024 | 6.37 MB | `2daa8f4de12dbc0fc96287a063d0b53c5612d2d4e141a2ce2ebd063927dcd75a` |
| `checkpoints/pa_lora_iptalker_s2026_ema.pth` | 2026 | 6.37 MB | `1012dabd6b0b2e915756e6679a3b1bad48c7fafeeb1fa0c55be82bcc182c88c1` |

Verify integrity:
```bash
sha256sum -c checkpoints/SHA256SUMS.txt
```

## Quick Reproduction

### 1. Reproduce $N=10$ Double-Blind MOS Statistics (No GPU Required)
Recomputes clip-level means, 95% $t$-CIs, $\mathrm{ICC}(2,1)$, $\mathrm{ICC}(2,10)$, Krippendorff's $\alpha$, and Holm-adjusted paired Wilcoxon $p$-values directly from the anonymized logs in `mos_blind_eval/ratings_N10/`:
```bash
python scripts/figures/analyze_mos_n10.py
```

### 2. Regenerate Quantitative Benchmark Plots (No GPU Required)
```bash
python scripts/figures/generate_fig5_yaw_curves_v2.py
python scripts/figures/generate_fig6_gt45_60.py
```

### 3. Training & Evaluation (Requires GPU + Upstream IPTalker + Datasets)
```bash
# Train PA-LoRA-IPTalker (1,200 steps, seed 456, warmup-EMA)
python palora/train_stage3_launcher.py \
  --mode single \
  --arm v2_full_s456 \
  --seed 456 \
  --train-manifest manifests/train_clean_v2_final_manifest.json \
  --models-ckpt weights/IPTalker_checkpoint.models_only.pth \
  --syncnet-ckpt weights/syncnet_256mouth.pth \
  --exp-dir runs/pa_lora_s456

# Evaluate a checkpoint with warmup-EMA and exact g=0 frontal bypass
python palora/eval_pa_lora.py \
  --ckpt checkpoints/pa_lora_iptalker_s456_ema.pth \
  --use-ema \
  --manifest data/test_manifest_v1.json \
  --net-g-frozen weights/IPTalker_checkpoint.net_g.pth \
  --syncnet-ckpt weights/syncnet_256mouth.pth \
  --out-dir runs/eval_s456

# Benchmark GPU throughput (BS=1/8, frontal bypass vs. active large-yaw) & CPU frontend latency
python palora/bench_speed.py \
  --v2-ckpt checkpoints/pa_lora_iptalker_s456_ema.pth \
  --net-g weights/IPTalker_checkpoint.net_g.pth
```

## Ethical Use & Provenance

Audio-driven video lip synchronization carries dual-use risks, including unauthorized speech alteration. The released code and LoRA checkpoints are intended solely for **academic research and licensed post-production workflows with explicit provenance disclosure**. Raw dataset videos (CelebV-HQ, HDTF) and third-party pretrained backbones are not redistributed in this repository; users must obtain them directly from their original sources under their respective licenses.

## Citation

If you find this code, evaluation benchmark, or analysis useful, please cite our manuscript (bibliographic metadata will be updated upon publication):

```bibtex
@article{palora_iptalker_2026,
  title   = {Geometry-Coupled Alignment and Dual-Gated Low-Rank Adaptation for Large-Yaw Audio-Driven Video Lip Synchronization},
  author  = {Authors},
  journal = {Under Review},
  year    = {2026},
  url     = {https://github.com/Jackking218/PA-LoRA-IPTalker}
}
```
