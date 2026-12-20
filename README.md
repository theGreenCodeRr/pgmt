<div align="center">

# PGMT: Pose-Grounded Multimodal Transformer

### *Reason-Slower, React-Faster: Render-Free Kinematic Grounding for Real-Time Embodied AI*

[![Research](https://img.shields.io/badge/Research-PhD_Pipeline_2026--2028-0A66C2?style=flat-square)](#5-phase-roadmap)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Phase 1](https://img.shields.io/badge/Phase_1-DS--GTA_Locked-2EA44F?style=flat-square)](#phase-1-results-ds-gta)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-6E7781?style=flat-square)](#license)

**MD NURUL ISLAM**  
*Graduate School of Software and Information Science, Iwate Prefectural University*

[Overview](#overview) · [Phase 1 Results](#phase-1-results-ds-gta) · [Quickstart](#quickstart-phase-1) · [Mathematical Formulation](#mathematical-formulation) · [5-Phase Roadmap](#5-phase-roadmap) · [Publications](#publications) · [Repository Structure](#repository-structure) · [Citation](#citation)

</div>

---

## Overview

Transitioning Vision-Language Models (VLMs) and Vision-Language-Action (VLA) models into real-time **Embodied AI** systems exposes three fundamental bottlenecks in human-activity understanding:

1. **Temporal Mismatch (5 Hz vs. 60 Hz):** Dense multimodal transformers operate at low visual frame rates (~1–10 Hz), failing to resolve rapid 3D human joint kinematics (~30–60 Hz) without excessive latency.
2. **3D-to-2D Rendering Irony:** Monolithic pixel models lack explicit 3D skeletal topology and are vulnerable to clutter and background bias, whereas rendering-based skeleton-to-LLM methods project sparse 3D skeletons back into dense 2D images—reintroducing heavy visual compute and VRAM bloat.
3. **Reasoning-Efficiency Paradox:** Unconstrained chain-of-thought prompting and multi-turn agentic loops inflate inference latency, preventing closed-loop deployment on resource-constrained edge robotics platforms (>25 FPS).

**PGMT (Pose-Grounded Multimodal Transformer)** addresses these limitations with a **"Reason-Slower, React-Faster"** paradigm. It decouples slow-changing RGB scene semantics (~3–5 Hz) from fast-changing 4-stream 3D skeletal kinematics (~30–60 Hz), compressing sparse skeletal dynamics directly into **24 orthogonal, part-grounded graph tokens** of shape `(B, T=6, Q=4, D=1024)`. These compact tokens bridge non-Euclidean 3D human kinematics directly to vision-language manifolds and sparse Mixture-of-Experts (MoE) LLMs without 3D-to-2D rendering.

### Six Design Pillars

| Pillar | Core Principle |
| :--- | :--- |
| **1. Structural Primacy** | Encode human motion natively as 4-stream 3D spatio-temporal graphs/hypergraphs rather than flattened 2D pixels. |
| **2. Asynchronicity** | Cache low-frequency scene semantics (~3–5 Hz) while streaming high-frequency 3D skeletal pose (~30–60 Hz) to sustain >25 FPS edge inference. |
| **3. Semantic Grounding** | Align sparse 3D kinematic tokens directly to continuous vision-language spaces for label-free, open-vocabulary understanding. |
| **4. Physical Consistency** | Anchor cross-modal representations in explicit 3D joints, directed bone vectors, and multi-stride velocities to suppress spatial hallucinations. |
| **5. Explainable Inference** | Enforce a structured **4-Step Grounded Multimodal Chain-of-Thought (Grounded MCoT)** reasoning protocol (*Actor & Object ID → Action Understanding → Spatial Grounding → Physical Verification*). |
| **6. Edge-Centricity** | Distill high-complexity physical reasoning into a compact sparse MoE LLM (`Qwen4-35B-A3B`, ~3B active parameters/token) optimized for embedded edge deployment. |

### Conceptual Architecture

```mermaid
flowchart LR
    subgraph IN["Dual-Rate Embodied Input"]
        RGB["Low-Rate RGB Scene (~3-5 Hz)\nFrozen Dual-Vision Encoders\n(DINOv2-Large + SigLIP-Large)"]
        SKEL["High-Rate 3D Skeleton (~30-60 Hz)\n4 Streams: Joints, Bones,\nJoint Velocity, Bone Velocity"]
    end

    subgraph ENC["Render-Free Kinematic Encoder"]
        HYP["MS-HyperTR-ST\nFactorized ST-Hypergraph + 1D RoPE\n5-Part Anatomical Pooling"]
        TOK["24 Part-Grounded Tokens\n(B, T=6, Q=4, D=1024)\nOrthogonal Anatomical Queries"]
    end

    subgraph ALIGN["Decoupled Dual-Manifold Alignment (Phase 1: DS-GTA)"]
        GEO["Geo Head (2L Residual MLP)\nSpatial & Part Grounding"]
        SEM["Sem Head (2L Residual MLP)\nOpen-Vocab Vision-Language Cone"]
    end

    subgraph REASON["Grounded Reasoning & Edge Robotics (Phases 2-5)"]
        LLM["Sparse MoE LLM\n(Qwen4-35B-A3B, ~3B Active)\n4-Step Grounded MCoT + DA-KD"]
        EDGE["Async Dual-Rate Edge Engine\nTensorRT + INT4 (>25 FPS)\nJetson AGX Orin / Thor"]
    end

    SKEL --> HYP --> TOK
    TOK --> GEO
    TOK --> SEM
    RGB -. "Offline Pretrain Alignment / Async Scene Cache" .-> GEO
    RGB -. "Open-Vocab Alignment" .-> SEM
    GEO --> LLM
    SEM --> LLM
    TOK --> LLM
    LLM --> EDGE
```

---

## Phase 1 Results (`DS-GTA`)

Phase 1 (**Dual-Stream Graph Token Alignment, `DS-GTA`**) is **completed and locked** on **NTU RGB+D 120** (`114,453` verified usable clips across 5 strictly isolated splits). `DS-GTA` uses **zero action labels** during pretraining, encodes unlabeled paired RGB frames strictly offline via frozen `DINOv2-ViT-L/14` (`304.37M`) and `SigLIP-L-384` vision (`316.28M`), and discards all visual encoders and pretraining auxiliaries (`10.55M`) at inference—running **100% skeleton-only, render-free** with **`28.47M`** parameters (`DS-GTA-Base` denotes the earlier `26.55M` standard spatio-temporal baseline).

### Locked NTU RGB+D 120 Benchmarks

| Benchmark | Split / Protocol | `DS-GTA-Base` (26.55M) | **`DS-GTA` (28.47M, Locked)** | Key Reference |
| :--- | :--- | :---: | :---: | :--- |
| **Frozen Linear Probe** | X-Sub / X-Set (`BN6144`) | `71.70%` / `73.60%` | **`79.81%` / `81.29%`** *(95.26% / 95.37% Top-5)* | SKEYES `79.1% / 80.1%`; MAMP `78.6% / 79.1%` |
| **Official SynSE ZSL** | `110/10` (`N=4,259`, 0 Labels) | `63.56%` | **`68.47%`** *(96.17% Top-5)* | InternVL3-8B `67.03%`; SMIE `65.74%`; SynSE `62.69%` |
| **Official SynSE ZSL** | `96/24` (`N=9,922`, 0 Labels) | `36.68%` | **`43.80%`** *(77.87% Top-5)* | SynSE `38.70%`; CADA-VAE `35.77%`; MotionLLM `33.62%` |
| **120-Way Open-Vocab ZSL** | X-Sub (`N=51,108`, Calibrated) | `20.88%` *(raw)* | **`25.41%` Top-1 / `60.42%` Top-5** | Frozen RGB SigLIP-L (`316.28M`): `23.18% / 53.95%` |
| **Strict Inductive Retrieval** | X-Sub (`N=51,108`, Geo QB-Norm) | `55.91% / 54.08%` *(raw)* | **`63.72%` S→R / `63.99%` R→S** *(90.89% / 92.23% Top-10)* | Sem Head: `6.51% / 23.48%` (confirms decoupling) |
| **Consumer GPU Efficiency** | RTX 4070 (`B=1`, BF16) | — | **`6.90 ms` (`145.0 Hz`), `0.18 GB`, `85.64 GFLOPs`, `24` tokens** | SkeletonLLM (RTX 4090): `191.6 ms` (`5.2 Hz`), `15.5 GB`, `~3,072` tokens |

### Phase 1 Releases & Pretrained Checkpoints

- **AROB 2027 Paper:** `TBD_AROB27_PAPER_URL` · **Slides:** `TBD_AROB27_SLIDES_URL`
- **Hugging Face Model Repo:** <!-- HF_REPO_START -->`TBD_HF_REPO_URL`<!-- HF_REPO_END -->

<details>
<summary><strong>Download Table — Locked DS-GTA Inference Weights (28.47M EMA, 108.7 MB each)</strong></summary>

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

</details>

---

## Quickstart (Phase 1)

See [`phase1/README.md`](phase1/README.md) for the complete reproduction workflow.

```bash
# 1. Offline dual-vision feature extraction (DINOv2-L + SigLIP-L, pretraining only)
python phase1/extract_features.py --data_root /path/to/ntu_rgbd --output_dir offline_features/ntu --resume

# 2. 200-epoch label-free DDP pretraining (2 GPUs)
torchrun --standalone --nproc_per_node=2 phase1/train.py \
  --protocol xsub --zsl_classes 0 --epochs 200 --batch_size 128 --window_size 20

# 3. Evaluation & consumer-GPU profiling
python phase1/eval/eval_lp_ceiling.py
python phase1/eval/eval_posthoc_zsl_ret.py
python phase1/eval/eval_latency_consumer.py --checkpoint checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth

# 4. Export standalone 28.47M EMA inference weights (optional: --push_to_hub --repo_id <USER>/<REPO>)
python phase1/export_weights.py --export_only
```

---

## Mathematical Formulation

### 1. Multi-Stream 3D Kinematic Representation

Given a 3D skeleton sequence sampled around $T=6$ anchor timestamps with contiguous temporal windows of length $W=20$, PGMT constructs four physical streams—root-centered 3D joint positions $\mathbf{J}$, directed anatomical bone vectors $\mathbf{B}$, frame-to-frame joint velocities $`\mathbf{V}_J`$, and angular bone velocities $`\mathbf{V}_B`$—and encodes them via a factorized Spatio-Temporal Hypergraph Transformer (`MS-HyperTR-ST`) with multi-scale anatomical graph priors $`\mathcal{A} = \{\mathbf{A}_1, \mathbf{A}_2, \mathbf{H}_{\text{part}}, \mathbf{H}_{\text{cross}}\}`$ and 1D Rotary Positional Embeddings (RoPE) into compact part-grounded tokens:

```math
\mathbf{Z}_{\text{kin}} = \mathcal{P}_{\text{part}}\Big(f_{\text{ST-Hyper}}\big(\mathbf{J}, \mathbf{B}, \mathbf{V}_J, \mathbf{V}_B; \mathcal{A}, \text{RoPE}_{\text{1D}}\big)\Big) \in \mathbb{R}^{T \times Q \times D}, \qquad (T=6,\quad Q=4,\quad D=1024)
```

where $`\mathcal{P}_{\text{part}}`$ pools the 25-joint skeletal graph into 5 anatomical body parts and cross-attends $Q=4$ orthogonal learnable role queries per anchor frame.

### 2. Decoupled Dual-Manifold Pretraining Objective (Phase 1)

To prevent geometric instance separation from distorting open-vocabulary language semantics, Phase 1 optimizes a **100% label-free** objective pairing decoupled geometric and semantic cross-modal alignment with asymmetric visible-only kinematic self-supervision:

```math
\mathcal{L}_{\text{Phase1}} = \underbrace{\lambda_{\text{EMA}}\mathcal{L}_{\text{EMA}} + \lambda_{\text{VIC}}\mathcal{L}_{\text{VICReg}} + \lambda_{\text{MAMP}}\mathcal{L}_{\text{MAMP}} + \lambda_{\text{Orth}}\mathcal{L}_{\text{Orth}}}_{\text{Pure Kinematic Self-Supervision and Token Diversity}} + \eta(e)\underbrace{\Big(\lambda_{\text{Geo}}\mathcal{L}_{\text{Geo}} + \lambda_{\text{Sem}}\mathcal{L}_{\text{Sem}} + \lambda_{\text{Delta}}\mathcal{L}_{\text{Delta}}\Big)}_{\text{Decoupled Visual-Kinematic Grounding}}
```

where $`\mathcal{L}_{\text{Geo}}`$ enforces global and 1-to-1 part-level geometric grounding, $`\mathcal{L}_{\text{Sem}}`$ anchors skeletal semantics inside the frozen vision-language cone, $`\mathcal{L}_{\text{Delta}}`$ aligns multi-scale temporal differences to cancel static room bias, $`\mathcal{L}_{\text{MAMP}}`$ reconstructs masked multi-stride motion velocities from visible-only tokens, and $\eta(e)$ applies late-stage cosine tapering (`1.00 → 0.55`, Epochs 121–200).

### 3. Render-Free Cross-Modal Grounding Bridge (Phases 2–3)

For multimodal reasoning without 3D-to-2D rendering, the 24 skeletal queries cross-attend over cached visual scene keys/values $`(\mathbf{K}_{\text{vis}}, \mathbf{V}_{\text{vis}})`$ and project directly into the token embedding space of the sparse MoE LLM (`Qwen4-35B-A3B`) to generate a physically verified 4-Step Grounded MCoT trace $`\mathbf{y} = (y_1, \dots, y_L)`$:

```math
\mathbf{H}_{\text{bridge}} = \mathcal{F}_{\text{proj}}\Big(\text{LN}\big(\text{CrossAttn}(\mathbf{Q}_{\text{geo}}, \mathbf{K}_{\text{vis}}, \mathbf{V}_{\text{vis}}) + \mathbf{Q}_{\text{sem}}\big)\Big)
```

```math
p_{\theta}(\mathbf{y} \mid \mathbf{H}_{\text{bridge}}, \mathbf{x}_{\text{prompt}}) = \prod_{l=1}^{L} p_{\theta}\big(y_l \mid y_{\lt l}, \mathbf{H}_{\text{bridge}}, \mathbf{x}_{\text{prompt}}\big)
```

### 4. Difficulty-Aware Knowledge Distillation with Physicality Gate (Phase 4)

In Phase 4, complex reasoning traces from the largest available frontier LLM $\mathcal{E}$ are selectively distilled into the compact sparse MoE $\mathcal{S}$ (`Qwen4-35B-A3B`) using a Physicality Gate $`g_{\text{phys}}(x) \in \{0, 1\}`$ that verifies 3D kinematic consistency and weights samples by difficulty $`w_{\text{diff}}(x)`$:

```math
\mathcal{L}_{\text{DA-KD}} = \mathbb{E}_{x \sim \mathcal{D}}\Big[\mathcal{L}_{\text{CE}}\big(\mathcal{S}(x), \mathbf{y}\big) + \alpha w_{\text{diff}}(x) g_{\text{phys}}(x)\mathcal{D}_{\text{distill}}\big(\mathcal{E}(x) \Vert \mathcal{S}(x)\big)\Big]
```

where $`\mathcal{D}_{\text{distill}}`$ supports either white-box top-$k$ logit / Spearman rank correlation (SRCC) distillation or black-box sequence-level trace distillation.

---

## 5-Phase Roadmap

```mermaid
flowchart LR
    P1["Phase 1 (Locked - Dec 2026)\nRender-Free Alignment (DS-GTA)\nNTU-120 | No LLM | AROB 2027"] --> P2["Phase 2 (Q1-Q2 2027)\nDirect Skeleton-to-LLM\nQwen4-35B-A3B | NTU-120 + PKU-MMD"]
    P2 --> P3["Phase 3 (Q2-Q3 2027)\n4-Step Grounded MCoT\nQwen4-35B-A3B | Toyota Smarthome"]
    P3 --> P4["Phase 4 (Q4 2027)\nDifficulty-Aware KD (DA-KD)\nFrontier LLM -> Qwen4-35B-A3B"]
    P4 --> P5["Phase 5 (2028)\nCross-View, Sim & Edge\nEgo-Exo4D + Isaac Sim (>25 FPS)"]
```

### Master Execution Summary

| Phase | Timeline | Core Contribution | Canonical Models | Datasets / Environments | Status |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **Phase 1** | Dec 2026 | Label-free, render-free Dual-Stream Graph Token Alignment (`DS-GTA`, 24 tokens) | `MS-HyperTR-ST` (`28.47M`) + Frozen `DINOv2-L` & `SigLIP-L` *(Pretrain only; No LLM)* | `NTU RGB+D 120` (5 isolated splits) | **Completed & Locked** |
| **Phase 2** | Q1–Q2 2027 | Direct skeleton-to-LLM alignment & full pretraining ablations (no 3D→2D rendering) | Frozen Phase 1 Encoder + `Qwen4-35B-A3B` | `NTU RGB+D 120` + `PKU-MMD` | Next |
| **Phase 3** | Q2–Q3 2027 | 4-Step Grounded MCoT physical verification & lightweight joint-retargeting adapter | Frozen Phase 1 Encoder + `Qwen4-35B-A3B` | `Toyota Smarthome` (31 HOI classes) | Planned |
| **Phase 4** | Q4 2027 | Difficulty-Aware Knowledge Distillation (`DA-KD`) + Physicality Gate + 4-bit profiling | Frontier LLM → `Qwen4-35B-A3B` | Reused verified corpora (`NTU-120`, `PKU-MMD`, `Toyota Smarthome`) | Planned |
| **Phase 5** | 2028 | Cross-view occlusion resilience, Async Dual-Rate Engine (`>25 FPS`), closed-loop robotics | `Qwen4-35B-A3B` (TensorRT + INT4) on `Jetson AGX Orin / Thor` | `Ego-Exo4D` + `NVIDIA Isaac Sim` / `Open X-Embodiment` | Planned |

---

## Publications

| Phase | Title | Venue | Datasets | Status | Artifacts |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **Phase 1** | *Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation* | **AROB 2027** | `NTU RGB+D 120` | `Camera-Ready` | Paper (`TBD_AROB27_PAPER_URL`) · Slides (`TBD_AROB27_SLIDES_URL`) |
| **Phase 2** | *Direct Render-Free Skeleton-to-LLM Alignment with Sparse MoE* *(Working Title)* | **Refereed Journal #1** | `NTU-120` + `PKU-MMD` | `Planned (2027)` | TBD |
| **Phase 3** | *4-Step Grounded Multimodal Chain-of-Thought for Physically Verified Activity Reasoning* *(Working Title)* | **Int'l Conference / Journal #2** | `Toyota Smarthome` | `Planned (2027)` | TBD |
| **Phase 4** | *Difficulty-Aware Knowledge Distillation for Compact Embodied MoE Reasoning* *(Working Title)* | **Conference / Journal #3** | `NTU-120` + `PKU-MMD` + `Toyota Smarthome` | `Planned (2027)` | TBD |
| **Phase 5** | *Asynchronous Real-Time Cross-View Embodied Reasoning & Robotic Deployment* *(Working Title)* | **Capstone Journal & PhD Dissertation** | `Ego-Exo4D` + `Isaac Sim` / `Open X-Embodiment` | `Planned (2028)` | TBD |

---

## Repository Structure

```text
PGMT/
├── README.md                          # Project overview, Phase 1 results, math formulation, and 5-phase roadmap
├── environment.yml                    # Python & PyTorch dependency specification
├── phase1/                            # LOCKED Phase 1 (DS-GTA): 28.47M render-free kinematic alignment
│   ├── architecture.py                # MS-HyperTR-ST, PartAwareQueryPooler, ClipTemporal, DSGTAInferenceModel
│   ├── dataset.py                     # 4-stream NTU-120 kinematic shard dataset
│   ├── common.py                      # Self-contained NTU-120 labels, prompts, and SigLIP text utilities
│   ├── extract_features.py            # Offline DINOv2-L + SigLIP-L dual-vision extractor
│   ├── train.py                       # 200-epoch label-free 2-GPU DDP pretraining
│   ├── export_weights.py              # Standalone 28.47M EMA exporter + Hugging Face Hub push & link sync
│   ├── eval/                          # Linear probe, SynSE ZSL, 120-way ZSL, retrieval, & consumer-GPU profiler
│   ├── slurm/                         # Reproducible cluster launch templates
│   └── README.md                      # Phase 1 reproduction & inference guide
└── phase2/                            # ISOLATED Phase 2 scaffold: compact MLLM integration & ablations
    └── README.md
```

---

## License

**Copyright © 2026 MD NURUL ISLAM. All Rights Reserved.**

> This repository is under active PhD research development. Phase 1 (`DS-GTA`) code and inference weights are prepared for open-source release alongside AROB 2027.

---

## Citation

If you find this framework or Phase 1 checkpoints helpful for your research, please cite:

```bibtex
@inproceedings{islam2027dsgta,
  title     = {Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation},
  author    = {Islam, MD Nurul and Madokoro, Hirokazu and Nix, Stephanie},
  booktitle = {Proceedings of the International Symposium on Artificial Life and Robotics (AROB)},
  year      = {2027}
}
```

---

## Author

- **MD NURUL ISLAM** — PhD Candidate, Graduate School of Software and Information Science, Iwate Prefectural University
- **Homepage:** [https://nurulislam.me](https://nurulislam.me)
- **Google Scholar:** *Coming Soon*
