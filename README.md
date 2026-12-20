<div align="center">

# PGMT: Pose-Grounded Multimodal Transformer

**Render-Free Kinematic Grounding for Real-Time Embodied AI**

[![Paper](https://img.shields.io/badge/Paper-AROB_2027-0A66C2?style=flat-square)](#publications)
[![Weights](https://img.shields.io/badge/Hugging_Face-DS--GTA--NTU120-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-6E7781?style=flat-square)](#license)

**MD Nurul Islam**  
*Graduate School of Software and Information Science, Iwate Prefectural University*

[Overview](#overview) · [Phase 1: DS-GTA](#phase-1-ds-gta) · [Quickstart](#quickstart) · [Roadmap](#research-roadmap) · [Publications](#publications) · [Citation](#citation)

</div>

---

## Overview

This repository contains the official PyTorch implementation of **PGMT (Pose-Grounded Multimodal Transformer)**, a multi-phase PhD research project investigating render-free 3D skeleton representation and multimodal reasoning for real-time embodied AI.

Current vision-language and skeleton-to-LLM methods face three practical bottlenecks:

1. **Temporal mismatch:** Dense vision-language models typically run at 1–10 Hz, which is too slow to track rapid 3D human motion (30–60 Hz).
2. **3D-to-2D rendering overhead:** Recent skeleton-to-LLM frameworks render sparse 3D skeletons back into 2D RGB video frames before passing them to large MLLMs, introducing heavy rendering latency and thousands of visual tokens per clip.
3. **Closed-set rigidity:** Conventional self-supervised skeleton encoders perform well on closed-set classification but cannot generalize to unseen actions described in natural language.

PGMT separates slow scene semantics (~3–5 Hz) from fast 3D skeletal kinematics (~30–60 Hz). In Phase 1 (**Dual-Stream Graph Token Alignment, `DS-GTA`**), we align a compact 4-channel 3D spatio-temporal hypergraph encoder (`MS-HyperTR-ST`) offline to frozen `DINOv2-ViT-L/14` and `SigLIP-L-384` encoders using zero action labels. At inference time, all RGB frames, frozen visual encoders, and pretraining auxiliaries are discarded: the `28.47M`-parameter model runs directly on raw 3D joint coordinates to produce **24 part-grounded graph tokens** `(B, 6, 4, 1024)` alongside decoupled geometric and semantic embeddings.

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        RGB["Unlabeled RGB Frames (Offline Pretrain Only)\nFrozen DINOv2-ViT-L/14 + SigLIP-L-384"]
        SKEL["3D Skeleton Sequence (25 Joints)\nJoints, Bones, Joint Velocity, Bone Velocity"]
    end

    subgraph ENC["DS-GTA Kinematic Encoder (28.47M Inference)"]
        HYP["MS-HyperTR-ST\nFactorized ST-Hypergraph + 1D RoPE"]
        TOK["24 Part-Grounded Tokens\n(B, T=6, Q=4, D=1024)"]
    end

    subgraph HEADS["Decoupled Readouts"]
        BB["Backbone Readout (24.27M)\nLinear Probing"]
        GEO["Geo Head (+2.10M)\n3D Geometry & Retrieval"]
        SEM["Sem Head (+2.10M)\nZero-Shot Text Matching"]
    end

    SKEL --> HYP --> TOK
    TOK --> BB
    TOK --> GEO
    TOK --> SEM
    RGB -. "Offline Pretrain Alignment Only" .-> GEO
    RGB -. "Offline Pretrain Alignment Only" .-> SEM
```

---

## Phase 1: `DS-GTA`

Phase 1 (`DS-GTA`) is **completed** and evaluated across five NTU RGB+D 120 splits (`114,453` usable clips). Pretraining uses zero action labels; inference is 100% skeleton-only and render-free. For ablation comparisons, `DS-GTA-Base` denotes our earlier `26.55M` 3-stream spatio-temporal baseline.

### Main Results on NTU RGB+D 120

| Task | Protocol / Split | `DS-GTA-Base` (26.55M) | **`DS-GTA` (28.47M)** | Published References |
| :--- | :--- | :---: | :---: | :--- |
| **Frozen Linear Probe** | X-Sub / X-Set (`BN6144`) | `71.70%` / `73.60%` | **`79.81%` / `81.29%`** *(95.26% / 95.37% Top-5)* | SKEYES `79.1% / 80.1%`, MAMP `78.6% / 79.1%` |
| **SynSE Zero-Shot** | `110/10` (`N=4,259`, 0 labels) | `63.56%` | **`68.47%`** *(96.17% Top-5)* | InternVL3-8B `67.03%`, SMIE `65.74%`, SynSE `62.69%` |
| **SynSE Zero-Shot** | `96/24` (`N=9,922`, 0 labels) | `36.68%` | **`43.80%`** *(77.87% Top-5)* | SynSE `38.70%`, CADA-VAE `35.77%`, MotionLLM `33.62%` |
| **120-Way Open-Vocab ZSL** | X-Sub (`N=51,108`, calibrated) | `20.88%` *(raw)* | **`25.41%` Top-1 / `60.42%` Top-5** | Frozen RGB SigLIP-L (`316.28M`): `23.18% / 53.95%` |
| **Inductive Retrieval** | X-Sub (`N=51,108`, Geo QB-Norm) | `55.91% / 54.08%` *(raw)* | **`63.72%` S→R / `63.99%` R→S** *(90.89% / 92.23% Top-10)* | Sem Head: `6.51% / 23.48%` |
| **Inference Efficiency** | RTX 4070 (`B=1`, BF16) | — | **`6.90 ms` (`145.0 Hz`), `0.18 GB`, `85.64 GFLOPs`, `24` tokens** | SkeletonLLM (RTX 4090): `191.6 ms` (`5.2 Hz`), `15.5 GB`, `~3,072` tokens |

### Pretrained Weights & Links

- **Pretrained Weights (Hugging Face):** <!-- HF_REPO_START -->[greenCodeRr/DS-GTA-NTU120](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)<!-- HF_REPO_END -->
- **Paper & Slides:** AROB 2027 camera-ready manuscript and presentation slides will be linked here upon proceedings publication.

<details>
<summary><strong>Direct Checkpoint Links (28.47M EMA Inference Weights, 108.7 MB each)</strong></summary>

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

</details>

---

## Quickstart

Full setup, feature extraction, training, and evaluation instructions are in [`phase1/README.md`](phase1/README.md).

```bash
# 1. Offline dual-vision feature extraction on NTU RGB+D 120 (pretraining only)
python phase1/extract_features.py --data_root /path/to/ntu_rgbd --output_dir offline_features/ntu --resume

# 2. 200-epoch label-free DDP pretraining (2 GPUs)
torchrun --standalone --nproc_per_node=2 phase1/train.py \
  --protocol xsub --zsl_classes 0 --epochs 200 --batch_size 128 --window_size 20

# 3. Evaluation and consumer-GPU latency profiling
python phase1/eval/eval_lp_ceiling.py
python phase1/eval/eval_posthoc_zsl_ret.py
python phase1/eval/eval_latency_consumer.py --checkpoint checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth

# 4. Export standalone 28.47M EMA inference weights
python phase1/export_weights.py --export_only
```

---

## Method Formulation (Phase 1)

Given a 3D skeleton sequence over $T=6$ temporal windows of $W=20$ frames, we construct four kinematic streams—root-centered 3D joints $\mathbf{J}$, directed bone vectors $\mathbf{B}$, joint velocity $`\mathbf{V}_J`$, and bone velocity $`\mathbf{V}_B`$—and encode them with `MS-HyperTR-ST` using four learnable anatomical priors $`\mathcal{A} = \{\mathbf{A}_1, \mathbf{A}_2, \mathbf{H}_{\text{part}}, \mathbf{H}_{\text{cross}}\}`$ and 1D RoPE:

```math
\mathbf{Z}_{\text{kin}} = \mathcal{P}_{\text{part}}\Big(f_{\text{ST-Hyper}}\big(\mathbf{J}, \mathbf{B}, \mathbf{V}_J, \mathbf{V}_B; \mathcal{A}, \text{RoPE}_{\text{1D}}\big)\Big) \in \mathbb{R}^{6 \times 4 \times 1024}
```

Pretraining minimizes a label-free objective combining cosine-tapered cross-modal visual alignment and intrinsic 3D kinematic self-supervision:

```math
\mathcal{L}_{\text{total}} = \eta(e)\Big(\lambda_s\mathcal{L}_{\text{sem}} + \lambda_\Delta\mathcal{L}_\Delta + \lambda_g\mathcal{L}_{\text{geo}} + \lambda_p\mathcal{L}_{\text{part}}\Big) + \mathcal{L}_{\text{MAMP}} + \mathcal{L}_{\text{EMA}} + \lambda_v\mathcal{L}_{\text{VIC}} + \lambda_o\mathcal{L}_{\text{orth}}
```

where $\eta(e)$ cosine-tapers from `1.00` to `0.55` across Epochs 121–200.

---

## Research Roadmap

| Phase | Focus | Datasets / Environments | Status |
| :---: | :--- | :--- | :---: |
| **Phase 1** | Label-free, render-free dual-stream kinematic alignment (`DS-GTA`, 24 tokens) | `NTU RGB+D 120` | **Completed (Released)** |
| **Phase 2** | Direct skeleton-to-LLM alignment & component ablations | `NTU RGB+D 120`, `PKU-MMD` | Next |
| **Phase 3** | Grounded Multimodal Chain-of-Thought (`Grounded MCoT`) for physical verification | `Toyota Smarthome` | Planned |
| **Phase 4** | Difficulty-Aware Knowledge Distillation (`DA-KD`) into compact MoE LLMs | Verified Phases 2–3 corpora | Planned |
| **Phase 5** | Cross-view occlusion resilience & real-time embedded deployment (`>25 FPS`) | `Ego-Exo4D`, `NVIDIA Isaac Sim` | Planned |

---

## Repository Layout

```text
PGMT/
├── README.md                  # Project overview, Phase 1 results, and roadmap
├── environment.yml            # Conda environment specification
├── phase1/                    # Phase 1 (DS-GTA): architecture, dataset, training, eval, and weight export
│   ├── architecture.py        # MS-HyperTR-ST, PartAwareQueryPooler, ClipTemporal, DSGTAInferenceModel
│   ├── dataset.py             # 4-stream NTU RGB+D 120 kinematic shard dataset
│   ├── common.py              # NTU-120 class names, prompts, and SigLIP text utilities
│   ├── extract_features.py    # Offline DINOv2-L + SigLIP-L feature extractor
│   ├── train.py               # 200-epoch label-free 2-GPU DDP training script
│   ├── export_weights.py      # Standalone 28.47M EMA weight exporter & Hugging Face Hub uploader
│   ├── eval/                  # Linear probe, SynSE ZSL, 120-way ZSL, retrieval, and latency scripts
│   ├── slurm/                 # Cluster launch templates
│   └── README.md              # Phase 1 reproduction and inference guide
└── phase2/                    # Phase 2: compact MLLM integration and ablations (upcoming)
    └── README.md
```

---

## Publications

- **Phase 1 (AROB 2027):** *Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation*, MD Nurul Islam, Hirokazu Madokoro, and Stephanie Nix — [Hugging Face Weights](https://huggingface.co/greenCodeRr/DS-GTA-NTU120) *(paper and slides link to be added upon publication)*.

---

## Dataset & License

- **NTU RGB+D 120:** We do not redistribute NTU RGB+D 120 videos or skeletons. Please request access directly from the [ROSE Lab at Nanyang Technological University](https://rose1.ntu.edu.sg/dataset/actionRecognition/) and follow its academic license terms.
- **Code License:** Copyright © 2026 MD Nurul Islam. All Rights Reserved.

---

## Citation

If you use this codebase or pretrained checkpoints in your research, please cite:

```bibtex
@inproceedings{islam2027dsgta,
  title     = {Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation},
  author    = {Islam, MD Nurul and Madokoro, Hirokazu and Nix, Stephanie},
  booktitle = {Proceedings of the International Symposium on Artificial Life and Robotics (AROB)},
  year      = {2027}
}
```

---

## Contact

- **MD Nurul Islam** — PhD Candidate, Graduate School of Software and Information Science, Iwate Prefectural University
- **Homepage:** https://nurulislam.me
