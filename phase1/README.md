# Phase 1: Dual-Stream Graph Token Alignment (`DS-GTA`)

This directory contains the PyTorch implementation of **DS-GTA** (Phase 1 of PGMT), a label-free and render-free 3D skeleton alignment framework evaluated on **NTU RGB+D 120**.

- **Inference model:** `28.47M` parameters (`24.27M` backbone + `4.21M` decoupled Geo and Sem two-layer residual MLP heads; `10.55M` pretraining auxiliaries and all frozen visual encoders are discarded after pretraining).
- **Input / Output:** 4-channel 3D kinematic input `(B, T=6, C=4, W=20, M=2, V=25, 3)` mapped to **24 part-grounded graph tokens** `(B, 6, 4, 1024)` plus L2-normalized `z_geo` and `z_sem` embeddings.
- **Pretrained weights:** Hosted on Hugging Face at <!-- HF_REPO_START -->[greenCodeRr/DS-GTA-NTU120](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)<!-- HF_REPO_END -->.

---

## Environment Setup

```bash
conda env create -f environment.yml
conda activate pgmt_env
```

All commands below assume execution from the repository root with `PYTHONPATH=.` (Python 3.10+, PyTorch 2.x with BF16 support, `transformers`, `timm`, `huggingface_hub`).

---

## 1. Data Preparation & Offline Feature Extraction

Obtain **NTU RGB+D 120** RGB videos and 3D skeleton files from the [ROSE Lab NTU portal](https://rose1.ntu.edu.sg/dataset/actionRecognition/) under its academic license.

Offline pretraining requires dual-vision descriptors extracted once from unlabeled paired RGB frames using frozen `DINOv2-ViT-L/14` (`304.37M`) and `SigLIP-L-384` vision (`316.28M`):

```bash
python phase1/extract_features.py \
  --data_root /path/to/ntu_rgbd \
  --skeleton_dir /path/to/ntu_rgbd/skeleton \
  --output_dir offline_features/ntu \
  --num_frames 6 --grid_size 6 --shard_size 5000 --resume
```

This writes 23 contiguous feature shards covering `114,453` usable NTU RGB+D 120 clips. For multi-GPU clusters, see `phase1/slurm/extract_features.slurm`.

---

## 2. Label-Free Pretraining (200 Epochs, 2-GPU DDP)

We train five separate models from scratch with zero action labels (`--protocol ∈ {xsub, xset, all}`, `--zsl_classes ∈ {0, 10, 24}`):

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

---

## 3. Evaluation & Latency Profiling

```bash
# Frozen linear probing (BN6144: 79.81% X-Sub / 81.29% X-Set)
python phase1/eval/eval_lp_ceiling.py
python phase1/eval/eval_lp_ceiling_xset.py

# SynSE 110/10 (68.47%), SynSE 96/24 (43.80%), 120-Way ZSL (25.41%), & Inductive Retrieval (63.72% / 63.99%)
python phase1/eval/eval_posthoc_zsl_ret.py

# Full X-Sub, X-Set, SynSE, and Full-Corpus evaluation suites
python phase1/eval/eval_suite.py
python phase1/eval/eval_batch.py
python phase1/eval/eval_zsl24_final.py

# Consumer-GPU BF16 latency, VRAM, and exact GFLOPs (RTX 4070: 6.90 ms / 145.0 Hz / 183.2 MB / 85.64 GFLOPs)
python phase1/eval/eval_latency_consumer.py \
  --checkpoint checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth
```

---

## 4. Pretrained Inference Checkpoints (`28.47M` EMA)

Pretrained EMA inference weights (stripped of optimizer states and pretraining auxiliaries) are available on Hugging Face:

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

To re-export inference weights from full training checkpoints locally:

```bash
python phase1/export_weights.py --export_only
```
