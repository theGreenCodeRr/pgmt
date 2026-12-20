# Phase 1: Dual-Stream Graph Token Alignment (`DS-GTA`)

**Status:** **LOCKED** (AROB 2027 Camera-Ready)  
**Model:** `DS-GTA` — `28.47M` inference parameters (`24.27M` backbone + `4.21M` decoupled Geo/Sem residual MLP heads; `39.02M` trainable during pretraining with `10.55M` auxiliary modules discarded at inference).  
**Input / Output:** 4-channel 3D kinematic tensor `(B, T=6, C=4, W=20, M=2, V=25, 3)` → **24 part-grounded graph tokens** `(B, 6, 4, 1024)` + decoupled L2-normalized `z_geo` and `z_sem` embeddings.

---

## Directory Layout

```text
phase1/
├── __init__.py                   # Exports DSGTAInferenceModel, DSGTAModel, DSGTADataset
├── common.py                     # Self-contained NTU-120 class names, prompts, SigLIP text helper
├── architecture.py               # MS-HyperTR-ST, PartAwareQueryPooler, ClipTemporal, ResidualMLPAdapter, DSGTAInferenceModel
├── dataset.py                    # 4-stream kinematic shard dataset (J, B, V_J, V_B; W=20)
├── extract_features.py           # Offline DINOv2-ViT-L/14 + SigLIP-L-384 dual-vision shard extractor
├── train.py                      # 200-epoch label-free 2-GPU DDP pretraining pipeline
├── export_weights.py             # Strips pretrain auxiliaries -> 28.47M EMA inference .pth + HF Hub push/sync
├── eval/
│   ├── eval_suite.py             # Full X-Sub EMA evaluation suite
│   ├── eval_batch.py             # X-Set, SynSE 110/10, Full-Corpus EMA batch evaluator + confusion matrices
│   ├── eval_zsl24_final.py       # Official SynSE 96/24 evaluator + master results JSON export
│   ├── eval_lp_ceiling.py        # Leak-free group-disjoint frozen linear-probe evaluator (X-Sub)
│   ├── eval_lp_ceiling_xset.py   # Leak-free group-disjoint frozen linear-probe evaluator (X-Set)
│   ├── eval_posthoc_zsl_ret.py   # Leak-free Ens14x ZSL calibration + inductive QB-Norm retrieval
│   ├── eval_ens14x_sync.py       # Apples-to-apples Ens14x Frozen RGB SigLIP-L check + CM sync
│   └── eval_latency_consumer.py  # Consumer-GPU BF16 latency, VRAM, & FlopCounterMode GFLOPs profiler
└── slurm/
    ├── extract_features.slurm    # 2-GPU parallel feature extraction launcher
    └── train_ds_gta.slurm        # 2-GPU DDP 200-epoch training launcher
```

---

## Reproduction Guide

Run all commands from the repository root (`PYTHONPATH=.`).

### 1. Offline Dual-Vision Feature Extraction (Pretraining Only)
Encodes paired unlabeled NTU RGB+D 120 frames with frozen `DINOv2-ViT-L/14` (`304.37M`) and `SigLIP-L-384` vision (`316.28M`) into 23 contiguous shards (`offline_features/ntu/`, `114,453` usable clips):
```bash
python phase1/extract_features.py \
  --data_root /path/to/ntu_rgbd \
  --skeleton_dir /path/to/ntu_rgbd/skeleton \
  --output_dir offline_features/ntu \
  --num_frames 6 --grid_size 6 --shard_size 5000 --resume
```

### 2. Label-Free 200-Epoch Pretraining (2-GPU DDP)
Trains `DS-GTA` from scratch with **zero action labels** (`PROTOCOL ∈ {xsub, xset, all}`, `ZSL_CLASSES ∈ {0, 10, 24}`):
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

### 3. Evaluation & Latency Profiling
```bash
# Frozen linear probe (leak-free group-disjoint BN6144: 79.81% X-Sub / 81.29% X-Set)
python phase1/eval/eval_lp_ceiling.py
python phase1/eval/eval_lp_ceiling_xset.py

# Official SynSE 110/10 (68.47%), SynSE 96/24 (43.80%), 120-Way ZSL (25.41%), & Inductive QB-Norm Retrieval (63.72% / 63.99%)
python phase1/eval/eval_posthoc_zsl_ret.py

# Consumer-GPU BF16 latency, peak VRAM, and exact GFLOPs (RTX 4070: 6.90 ms / 145.0 Hz / 183.2 MB / 85.64 GFLOPs)
python phase1/eval/eval_latency_consumer.py \
  --checkpoint checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth
```

### 4. Exporting Standalone `28.47M` Inference Weights (& Optional Hugging Face Push)
```bash
# Local export + strict=True verification (28,471,838 params) -> exports/phase1_hf/
python phase1/export_weights.py --export_only

# Push to Hugging Face Hub & auto-sync markdown links
python phase1/export_weights.py --push_to_hub --repo_id <USER>/<REPO>
```

---

## Pretrained Checkpoints (`28.47M` EMA Skeleton-Only Inference)

- **Hugging Face Model Repo:** <!-- HF_REPO_START -->`TBD_HF_REPO_URL`<!-- HF_REPO_END -->

<!-- HF_LINKS_START -->
| Exported File | Source Split / Epoch | Primary Benchmark | Hugging Face URL |
| :--- | :--- | :--- | :--- |
| `ds_gta_xsub.pth` | `xsub_zsl0` (Ep 100 EMA) | X-Sub LP (`79.81%`) & Ind. Retrieval (`63.72% / 63.99%`) | `TBD_HF_URL/ds_gta_xsub.pth` |
| `ds_gta_xsub_zsl120.pth` | `xsub_zsl0` (Ep 150 `best_val` EMA) | 120-Way ZSL (`25.41% / 60.42%`) & RTX 4070 Latency (`145.0 Hz`) | `TBD_HF_URL/ds_gta_xsub_zsl120.pth` |
| `ds_gta_xset.pth` | `xset_zsl0` (Ep 100 EMA) | X-Set LP (`81.29%`) | `TBD_HF_URL/ds_gta_xset.pth` |
| `ds_gta_synse110_10.pth` | `xsub_zsl10` (Ep 100 EMA) | Official SynSE `110/10` ZSL (`68.47%` / `96.17%` Top-5) | `TBD_HF_URL/ds_gta_synse110_10.pth` |
| `ds_gta_synse96_24.pth` | `xsub_zsl24` (Ep 100 EMA) | Official SynSE `96/24` ZSL (`43.80%` / `77.87%` Top-5) | `TBD_HF_URL/ds_gta_synse96_24.pth` |
| `ds_gta_full_corpus.pth` | `all_zsl0` (Ep 200 `latest` EMA) | Full-Corpus Retrieval (`97.33%` Fused / `96.20%` Geo) | `TBD_HF_URL/ds_gta_full_corpus.pth` |
| `siglip_ntu120_text_emb.pt` | Offline Cached Prototypes | Frozen `SigLIP-L-384` NTU-120 Text Prototypes | `TBD_HF_URL/siglip_ntu120_text_emb.pt` |
<!-- HF_LINKS_END -->

### Minimal Inference Snippet
```python
import torch
from phase1.architecture import DSGTAInferenceModel

ckpt = torch.load("exports/phase1_hf/ds_gta_xsub.pth", map_location="cpu", weights_only=False)
model = DSGTAInferenceModel(window_size=ckpt["window_size"]).eval()
model.load_state_dict(ckpt["state_dict"], strict=True)

kin = torch.zeros(1, 6, 4, 20, 2, 25, 3)   # (B, T=6, 4 streams, W=20, M=2, V=25, 3)
mask = torch.ones(1, 6, 20, 2, dtype=torch.bool)
with torch.inference_mode():
    out = model(kin, subject_mask=mask)
# out["tokens"]: (1, 6, 4, 1024) | out["z_geo"]: (1, 1024) | out["z_sem"]: (1, 1024)
```
