<div align="center">

# Phase 1: Dual-Stream Graph Token Alignment (`DS-GTA`)

**Render-Free, Label-Free 3D Skeleton Representation for Zero-Shot and Self-Supervised Action Understanding**

[![Paper](https://img.shields.io/badge/Paper-AROB_2027-0A66C2?style=flat-square)](#citation)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-DS--GTA--NTU120-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

[Overview](#overview) · [Architecture & Objective](#architecture--objective) · [Results](#benchmarks-on-ntu-rgbd-120) · [Pretrained Weights](#pretrained-inference-checkpoints-2847m-ema) · [Reproduction](#reproduction-guide) · [Citation](#citation)

</div>

---

## Overview

This directory contains the self-contained PyTorch implementation of **DS-GTA** (Phase 1 of [PGMT](../README.md)), evaluated on **NTU RGB+D 120** (`114,453` usable clips across five protocols).

During offline pretraining only, `DS-GTA` encodes unlabeled paired RGB frames with frozen `DINOv2-ViT-L/14` (`304.37M`) and `SigLIP-L-384` vision (`316.28M`) encoders (`620.65M` frozen visual parameters total) using **zero action labels**. At inference, all RGB inputs, frozen visual encoders, and pretraining auxiliaries (`10.55M`) are discarded. The deployed `28.47M`-parameter encoder (`24.27M` backbone + `4.21M` decoupled geometric and semantic residual MLP heads) runs directly on raw 3D joint coordinates without 3D-to-2D rendering, emitting **24 part-grounded graph tokens** `(B, 6, 4, 1024)` alongside decoupled geometric (`z_geo`) and semantic (`z_sem`) embeddings.

For ablation comparisons in our benchmarks below, **`DS-GTA-Base`** refers to our earlier `26.55M` 3-stream spatio-temporal baseline (`100` epochs, linear projection heads).

---

## Architecture & Objective

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        RGB["Unlabeled RGB Frames (Offline Pretrain Only)\nFrozen DINOv2-ViT-L/14 (304.37M) + SigLIP-L-384 Vision (316.28M)"]
        SKEL["3D Skeleton Sequence (25 Joints)\n4 Streams: Joints, Bones, Joint Velocity, Bone Velocity"]
    end

    subgraph ENC["DS-GTA Kinematic Encoder (28.47M Inference)"]
        HYP["MS-HyperTR-ST (13.35M)\n6 Factorized ST-Hypergraph Blocks + 1D RoPE"]
        TOK["Part-Aware Query Pooler (4.60M) + Clip Transformer (6.31M)\n24 Part-Grounded Tokens: (B, T=6, Q=4, D=1024)"]
    end

    subgraph HEADS["Decoupled Readouts (Skeleton-Only Inference)"]
        BB["Backbone Readout (24.27M)\nFrozen Linear Probing (BN6144)"]
        GEO["Geo Head (+2.10M, 2L Residual MLP)\n3D Geometry & Skeleton-RGB Retrieval"]
        SEM["Sem Head (+2.10M, 2L Residual MLP)\nOpen-Vocabulary Zero-Shot Matching"]
    end

    SKEL --> HYP --> TOK
    TOK --> BB
    TOK --> GEO
    TOK --> SEM
    RGB -. "Offline Pretrain Alignment Only" .-> GEO
    RGB -. "Offline Pretrain Alignment Only" .-> SEM
```

### Multi-Stream Kinematic Encoding

Given a 3D skeleton sequence sampled over $T=6$ contiguous temporal windows of $W=20$ frames (temporal patch size `2`, stride `2` → $W'=10$ steps), we construct four kinematic channels—root-centered 3D joint positions $\mathbf{J}$, 24 directed anatomical bone vectors $\mathbf{B}$, frame-to-frame joint velocity $`\mathbf{V}_J`$, and bone velocity $`\mathbf{V}_B`$—and encode them with `MS-HyperTR-ST` using four learnable anatomical priors $`\mathcal{A} = \{\mathbf{A}_1, \mathbf{A}_2, \mathbf{H}_{\text{part}}, \mathbf{H}_{\text{cross}}\}`$ and 1D Rotary Position Embeddings (RoPE):

```math
\mathbf{Z}_{\text{kin}} = \mathcal{P}_{\text{part}}\Big(f_{\text{ST-Hyper}}\big(\mathbf{J}, \mathbf{B}, \mathbf{V}_J, \mathbf{V}_B; \mathcal{A}, \text{RoPE}_{\text{1D}}\big)\Big) \in \mathbb{R}^{6 \times 4 \times 1024}
```

To prevent geometric instance separation from interfering with open-vocabulary category semantics, $`\mathbf{Z}_{\text{kin}}`$ branches into decoupled two-layer residual MLP heads (`Geo` and `Sem`, `+2.10M` each) and a direct EMA `Backbone` readout (`24.27M`).

### Label-Free Pretraining Objective

Pretraining optimizes a label-free objective combining cosine-tapered cross-modal visual alignment and intrinsic 3D kinematic self-supervision:

```math
\mathcal{L}_{\text{total}} = \eta(e)\Big(\lambda_s\mathcal{L}_{\text{sem}} + \lambda_\Delta\mathcal{L}_\Delta + \lambda_g\mathcal{L}_{\text{geo}} + \lambda_p\mathcal{L}_{\text{part}}\Big) + \mathcal{L}_{\text{MAMP}} + \mathcal{L}_{\text{EMA}} + \lambda_v\mathcal{L}_{\text{VIC}} + \lambda_o\mathcal{L}_{\text{orth}}
```

where $`\mathcal{L}_{\text{sem}}`$ aligns global semantics to frozen SigLIP-L, $`\mathcal{L}_\Delta`$ matches temporal motion deltas to cancel static background bias, $`\mathcal{L}_{\text{geo}}`$ and $`\mathcal{L}_{\text{part}}`$ align global and five-part DINOv2-L geometry, $`\mathcal{L}_{\text{MAMP}}`$ reconstructs 80.8% masked motion velocities from visible-only tokens (`19.2%` visible), $`\mathcal{L}_{\text{EMA}}`$ enforces $360^\circ$ yaw invariance across backbone and heads, $`\mathcal{L}_{\text{VIC}}`$ prevents dimensional collapse, $`\mathcal{L}_{\text{orth}}`$ decorrelates the $Q=4$ part queries, and $\eta(e)$ cosine-tapers from `1.00` to `0.55` across Epochs 121–200.

---

## Benchmarks on NTU RGB+D 120

All pretraining runs use **zero action labels**; all inference evaluations are **100% skeleton-only and render-free**.

| Task | Protocol / Split | `DS-GTA-Base` (26.55M) | **`DS-GTA` (28.47M)** | Published References |
| :--- | :--- | :---: | :---: | :--- |
| **Frozen Linear Probe** | X-Sub / X-Set (`BN6144`) | `71.70%` / `73.60%` | **`79.81%` / `81.29%`** *(95.26% / 95.37% Top-5)* | SKEYES `79.1% / 80.1%`, MAMP `78.6% / 79.1%` |
| **SynSE Zero-Shot** | `110/10` (`N=4,259`, 0 labels) | `63.56%` | **`68.47%`** *(96.17% Top-5)* | InternVL3-8B `67.03%`, SMIE `65.74%`, SynSE `62.69%` |
| **SynSE Zero-Shot** | `96/24` (`N=9,922`, 0 labels) | `36.68%` | **`43.80%`** *(77.87% Top-5)* | SynSE `38.70%`, CADA-VAE `35.77%`, MotionLLM `33.62%` |
| **120-Way Open-Vocab ZSL** | X-Sub (`N=51,108`, calibrated) | `20.88%` *(raw)* | **`25.41%` Top-1 / `60.42%` Top-5** | Frozen RGB SigLIP-L (`316.28M`): `23.18% / 53.95%` |
| **Inductive Retrieval** | X-Sub (`N=51,108`, Geo QB-Norm) | `55.91% / 54.08%` *(raw)* | **`63.72%` S→R / `63.99%` R→S** *(90.89% / 92.23% Top-10)* | Sem Head: `6.51% / 23.48%` |
| **Inference Efficiency** | RTX 4070 (`B=1`, BF16) | — | **`6.90 ms` (`145.0 Hz`), `0.18 GB`, `85.64 GFLOPs`, `24` tokens** | SkeletonLLM (RTX 4090): `191.6 ms` (`5.2 Hz`), `15.5 GB`, `~3,072` tokens |

*Internal readout breakdown (`DS-GTA`, `epoch_100` EMA, X-Sub / X-Set Top-1): `Geo Base1024` `63.04% / 64.98%`, `Sem Base1024` `64.41% / 66.09%`, `Fused Base1024` `67.85% / 69.52%`, `Backbone Base1024` `73.79% / 75.87%`, `Backbone BN1024` `77.12% / 79.13%`, `Backbone BN6144` `79.81% / 81.29%`. On-the-fly novel SigLIP-L prompt encoding adds `5.56 ms` once per new query.*

---

## Pretrained Inference Checkpoints (`28.47M` EMA)

Pretrained EMA inference weights (stripped of optimizer states and pretraining auxiliaries; `108.7 MB` each in `float32`, exact `28,471,838` parameters) are hosted on Hugging Face at <!-- HF_REPO_START -->[greenCodeRr/DS-GTA-NTU120](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)<!-- HF_REPO_END -->:

<!-- HF_LINKS_START -->
| Exported File | Source Split / Epoch | Primary Benchmark | Hugging Face URL |
| :--- | :--- | :--- | :--- |
| `ds_gta_xsub.pth` | `xsub_zsl0` (Ep 100 EMA) | X-Sub LP (`79.81%`) & Ind. Retrieval (`63.72% / 63.99%`) | [ds_gta_xsub.pth](https://huggingface.co/greenCodeRr/DS-GTA-NTU120/resolve/main/ds_gta_xsub.pth) |
| `ds_gta_xsub_zsl120.pth` | `xsub_zsl0` (Ep 150 `best_val` EMA) | 120-Way ZSL (`25.41% / 60.42%`) & RTX 4070 Latency (`145.0 Hz`) | [ds_gta_xsub_zsl120.pth](https://huggingface.co/greenCodeRr/DS-GTA-NTU120/resolve/main/ds_gta_xsub_zsl120.pth) |
| `ds_gta_xset.pth` | `xset_zsl0` (Ep 100 EMA) | X-Set LP (`81.29%`) | [ds_gta_xset.pth](https://huggingface.co/greenCodeRr/DS-GTA-NTU120/resolve/main/ds_gta_xset.pth) |
| `ds_gta_synse110_10.pth` | `xsub_zsl10` (Ep 100 EMA) | Official SynSE `110/10` ZSL (`68.47%` / `96.17%` Top-5) | [ds_gta_synse110_10.pth](https://huggingface.co/greenCodeRr/DS-GTA-NTU120/resolve/main/ds_gta_synse110_10.pth) |
| `ds_gta_synse96_24.pth` | `xsub_zsl24` (Ep 100 EMA) | Official SynSE `96/24` ZSL (`43.80%` / `77.87%` Top-5) | [ds_gta_synse96_24.pth](https://huggingface.co/greenCodeRr/DS-GTA-NTU120/resolve/main/ds_gta_synse96_24.pth) |
| `ds_gta_full_corpus.pth` | `all_zsl0` (Ep 200 `latest` EMA) | Full-Corpus Retrieval (`97.33%` Fused / `96.20%` Geo) | [ds_gta_full_corpus.pth](https://huggingface.co/greenCodeRr/DS-GTA-NTU120/resolve/main/ds_gta_full_corpus.pth) |
| `siglip_ntu120_text_emb.pt` | Offline Cached Prototypes | Frozen `SigLIP-L-384` NTU-120 Text Prototypes | [siglip_ntu120_text_emb.pt](https://huggingface.co/greenCodeRr/DS-GTA-NTU120/resolve/main/siglip_ntu120_text_emb.pt) |
<!-- HF_LINKS_END -->

### Loading a Checkpoint in PyTorch

```python
import torch
from huggingface_hub import hf_hub_download
from phase1.architecture import DSGTAInferenceModel

ckpt_path = hf_hub_download(repo_id="greenCodeRr/DS-GTA-NTU120", filename="ds_gta_xsub.pth")
ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

model = DSGTAInferenceModel(window_size=ckpt["window_size"]).eval()
model.load_state_dict(ckpt["state_dict"], strict=True)

# Input: (B, T=6, 4 kinematic streams, W=20, M=2 subjects, V=25 joints, 3 coords)
kin = torch.zeros(1, 6, 4, 20, 2, 25, 3)
mask = torch.ones(1, 6, 20, 2, dtype=torch.bool)
with torch.inference_mode():
    out = model(kin, subject_mask=mask)
# out["tokens"]: (1, 6, 4, 1024), out["z_geo"]: (1, 1024), out["z_sem"]: (1, 1024)
```

---

## Reproduction Guide

All commands below assume execution from the repository root with `PYTHONPATH=.` (Python 3.10+, PyTorch 2.x with BF16 support, `transformers`, `timm`, `huggingface_hub`).

### 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate pgmt_env
```

### 2. Offline Dual-Vision Feature Extraction (Pretraining Only)

Extract `DINOv2-ViT-L/14` and `SigLIP-L-384` visual descriptors once from unlabeled NTU RGB+D 120 RGB frames (`23` shards covering `114,453` usable clips):

```bash
python phase1/extract_features.py \
  --data_root /path/to/ntu_rgbd \
  --skeleton_dir /path/to/ntu_rgbd/skeleton \
  --output_dir offline_features/ntu \
  --num_frames 6 --grid_size 6 --shard_size 5000 --resume
```

For multi-GPU clusters, see `phase1/slurm/extract_features.slurm`.

### 3. Label-Free 200-Epoch Pretraining (2-GPU DDP)

Train any of the five splits (`--protocol ∈ {xsub, xset, all}`, `--zsl_classes ∈ {0, 10, 24}`):

```bash
torchrun --standalone --nproc_per_node=2 phase1/train.py \
  --protocol xsub \
  --zsl_classes 0 \
  --epochs 200 \
  --batch_size 128 \
  --window_size 20 \
  --w_vis 4 \
  --lr 3e-4 \
  --feature_dir offline_features/ntu \
  --skeleton_dir /path/to/ntu_rgbd/skeleton \
  --save_dir checkpoints/phase1/ds_gta
```

See `phase1/slurm/train_ds_gta.slurm` for a Slurm DDP launch template.

### 4. Evaluation, Latency Profiling & Weight Export

```bash
# Frozen linear probing (BN6144: 79.81% X-Sub / 81.29% X-Set)
python phase1/eval/eval_lp_ceiling.py
python phase1/eval/eval_lp_ceiling_xset.py

# SynSE 110/10 (68.47%), SynSE 96/24 (43.80%), 120-Way ZSL (25.41%), & Inductive Retrieval (63.72% / 63.99%)
python phase1/eval/eval_posthoc_zsl_ret.py

# Full X-Sub, X-Set, SynSE, and Full-Corpus evaluation scripts
python phase1/eval/eval_suite.py
python phase1/eval/eval_batch.py
python phase1/eval/eval_zsl24_final.py

# Consumer-GPU BF16 latency, peak VRAM, and exact GFLOPs (RTX 4070: 6.90 ms / 145.0 Hz / 183.2 MB / 85.64 GFLOPs)
python phase1/eval/eval_latency_consumer.py \
  --checkpoint checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth

# Export standalone 28.47M EMA inference checkpoints locally
python phase1/export_weights.py --export_only
```

---

## Dataset License & Citation

- **NTU RGB+D 120:** We do not redistribute NTU RGB+D 120 videos or skeletons. Please request access directly from the [ROSE Lab at Nanyang Technological University](https://rose1.ntu.edu.sg/dataset/actionRecognition/) under its academic license.
- **Code License:** Copyright © 2026 MD Nurul Islam. All Rights Reserved.

If you use this codebase or pretrained checkpoints in your research, please cite:

```bibtex
@inproceedings{islam2027dsgta,
  title     = {Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation},
  author    = {Islam, MD Nurul and Madokoro, Hirokazu and Nix, Stephanie},
  booktitle = {Proceedings of the International Symposium on Artificial Life and Robotics (AROB)},
  year      = {2027}
}
```
