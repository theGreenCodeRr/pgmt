<div align="center">

# PGMT: Pose-Grounded Multimodal Transformer

### *Reason-Slower, React-Faster: Render-Free Kinematic Grounding for Real-Time Embodied AI*

[![Research](https://img.shields.io/badge/Research-PhD_Pipeline_2026--2028-0A66C2?style=flat-square)](#5-phase-roadmap)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Phase 1](https://img.shields.io/badge/Phase_1-Active-2EA44F?style=flat-square)](#5-phase-roadmap)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-6E7781?style=flat-square)](#license)

**MD NURUL ISLAM**  
*Graduate School of Software and Information Science, Iwate Prefectural University*

[Overview](#overview) · [Mathematical Formulation](#mathematical-formulation) · [5-Phase Roadmap](#5-phase-roadmap) · [Publications](#publications) · [Repository Structure](#repository-structure) · [Citation](#citation)

</div>

---

## Overview

Transitioning Vision-Language Models (VLMs) and Vision-Language-Action (VLA) models into real-time **Embodied AI** systems exposes three fundamental bottlenecks in human-activity understanding:

1. **Temporal Mismatch (5 Hz vs. 60 Hz):** Dense multimodal transformers operate at low visual frame rates (~1–10 Hz), failing to resolve rapid 3D human joint kinematics (~30–60 Hz) without excessive latency.
2. **3D-to-2D Rendering Irony:** Monolithic pixel models lack explicit 3D skeletal topology and are vulnerable to clutter and background bias, whereas rendering-based skeleton-to-LLM methods project sparse 3D skeletons back into dense 2D images—reintroducing heavy visual compute and VRAM bloat.
3. **Reasoning-Efficiency Paradox:** Unconstrained chain-of-thought prompting and multi-turn agentic loops inflate inference latency, preventing closed-loop deployment on resource-constrained edge robotics platforms ($>25\text{ FPS}$).

**PGMT (Pose-Grounded Multimodal Transformer)** addresses these limitations with a **"Reason-Slower, React-Faster"** paradigm. It decouples slow-changing RGB scene semantics (~3–5 Hz) from fast-changing 4-stream 3D skeletal kinematics (~30–60 Hz), compressing sparse skeletal dynamics directly into **24 orthogonal, part-grounded graph tokens** of shape `(B, T=6, Q=4, D=1024)`. These compact tokens bridge non-Euclidean 3D human kinematics directly to vision-language manifolds and sparse Mixture-of-Experts (MoE) LLMs without 3D-to-2D rendering.

### Six Design Pillars

| Pillar | Core Principle |
| :--- | :--- |
| **1. Structural Primacy** | Encode human motion natively as 4-stream 3D spatio-temporal graphs/hypergraphs rather than flattened 2D pixels. |
| **2. Asynchronicity** | Cache low-frequency scene semantics (~3–5 Hz) while streaming high-frequency 3D skeletal pose (~30–60 Hz) to sustain $>25\text{ FPS}$ edge inference. |
| **3. Semantic Grounding** | Align sparse 3D kinematic tokens directly to continuous vision-language spaces for label-free, open-vocabulary understanding. |
| **4. Physical Consistency** | Anchor cross-modal representations in explicit 3D joints, directed bone vectors, and multi-stride velocities to suppress spatial hallucinations. |
| **5. Explainable Inference** | Enforce a structured **4-Step Grounded Multimodal Chain-of-Thought (Grounded MCoT)** reasoning protocol (*Actor & Object ID → Action Understanding → Spatial Grounding → Physical Verification*). |
| **6. Edge-Centricity** | Distill high-complexity physical reasoning into a compact sparse MoE Learner LLM (`Qwen4-35B-A3B`, ~3B active parameters/token) optimized for embedded edge deployment. |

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

    subgraph ALIGN["Decoupled Dual-Manifold Alignment (Phase 1)"]
        GEO["Geo Head (Residual MLP)\nSpatial & Part Grounding"]
        SEM["Sem Head (Residual MLP)\nOpen-Vocab Vision-Language Cone"]
    end

    subgraph REASON["Grounded Reasoning & Edge Robotics (Phases 2-5)"]
        LLM["Sparse MoE Learner LLM\n(Qwen4-35B-A3B, ~3B Active)\n4-Step Grounded MCoT + DA-KD"]
        EDGE["Async Dual-Rate Edge Engine\nTensorRT + INT4 (>25 FPS)\nJetson AGX Orin / Thor"]
    end

    SKEL --> HYP --> TOK
    TOK --> GEO
    TOK --> SEM
    RGB -. "Pretrain Distillation / Async Scene Cache" .-> GEO
    RGB -. "Open-Vocab Alignment" .-> SEM
    GEO --> LLM
    SEM --> LLM
    TOK --> LLM
    LLM --> EDGE
```

> **Results & Checkpoints:** *Coming Soon (Updated per phase upon benchmark verification and publication).*

---

## Mathematical Formulation

### 1. Multi-Stream 3D Kinematic Representation

Given a 3D skeleton sequence sampled around $T=6$ anchor timestamps with contiguous temporal windows of length $W$, PGMT constructs four physical streams—root-centered 3D joint positions $\mathbf{J}$, directed anatomical bone vectors $\mathbf{B}$, frame-to-frame joint velocities $\mathbf{V}_J$, and angular bone velocities $\mathbf{V}_B$—and encodes them via a factorized Spatio-Temporal Hypergraph Transformer (`MS-HyperTR-ST`) with multi-scale anatomical graph priors $\mathcal{A} = \lbrace \mathbf{A}_1, \mathbf{A}_2, \mathbf{H}_{\text{part}}, \mathbf{H}_{\text{cross}} \rbrace$ and 1D Rotary Positional Embeddings (RoPE) into compact part-grounded tokens:

```math
\mathbf{Z}_{\text{kin}} = \mathcal{P}_{\text{part}}\Big(f_{\text{ST-Hyper}}\big(\mathbf{J}, \mathbf{B}, \mathbf{V}_J, \mathbf{V}_B; \mathcal{A}, \text{RoPE}_{\text{1D}}\big)\Big) \in \mathbb{R}^{T \times Q \times D}, \qquad (T=6,\quad Q=4,\quad D=1024)
```

where $\mathcal{P}_{\text{part}}$ pools the 25-joint skeletal graph into 5 anatomical body parts and cross-attends $Q=4$ orthogonal learnable role queries per anchor frame.

### 2. Decoupled Dual-Manifold Pretraining Objective (Phase 1)

To prevent geometric instance separation from distorting open-vocabulary language semantics, Phase 1 optimizes a **100% label-free** objective pairing decoupled geometric and semantic cross-modal alignment with asymmetric visible-only kinematic self-supervision:

```math
\mathcal{L}_{\text{Phase1}} = \underbrace{\lambda_{\text{EMA}}\mathcal{L}_{\text{EMA}} + \lambda_{\text{VIC}}\mathcal{L}_{\text{VICReg}} + \lambda_{\text{MAMP}}\mathcal{L}_{\text{MAMP}} + \lambda_{\text{Orth}}\mathcal{L}_{\text{Orth}}}_{\text{Pure Kinematic Self-Supervision and Token Diversity}} + \gamma(t)\underbrace{\Big(\lambda_{\text{Geo}}\mathcal{L}_{\text{Geo}} + \lambda_{\text{Sem}}\mathcal{L}_{\text{Sem}} + \lambda_{\text{Delta}}\mathcal{L}_{\text{Delta}}\Big)}_{\text{Decoupled Visual-Kinematic Grounding}}
```

where $\mathcal{L}_{\text{Geo}}$ enforces global and 1-to-1 part-level geometric grounding, $\mathcal{L}_{\text{Sem}}$ anchors skeletal semantics inside the frozen vision-language cone, $\mathcal{L}_{\text{Delta}}$ aligns multi-scale temporal differences to cancel static room bias, $\mathcal{L}_{\text{MAMP}}$ reconstructs masked multi-stride motion velocities from visible-only tokens, and $\gamma(t)$ applies late-stage cross-modal tapering.

### 3. Render-Free Cross-Modal Grounding Bridge (Phases 2–3)

For multimodal reasoning without 3D-to-2D rendering, the 24 skeletal queries cross-attend over cached visual scene keys/values $(\mathbf{K}_{\text{vis}}, \mathbf{V}_{\text{vis}})$ and project directly into the token embedding space of the sparse MoE Learner LLM (`Qwen4-35B-A3B`) to generate a physically verified 4-Step Grounded MCoT trace $\mathbf{y} = (y_1, \dots, y_L)$:

```math
\mathbf{H}_{\text{bridge}} = \mathcal{F}_{\text{proj}}\Big(\text{LN}\big(\text{CrossAttn}(\mathbf{Q}_{\text{geo}}, \mathbf{K}_{\text{vis}}, \mathbf{V}_{\text{vis}}) + \mathbf{Q}_{\text{sem}}\big)\Big), \qquad p_{\theta}(\mathbf{y} \mid \mathbf{H}_{\text{bridge}}, \mathbf{x}_{\text{prompt}}) = \prod_{l=1}^{L} p_{\theta}\big(y_l \mid y_{<l}, \mathbf{H}_{\text{bridge}}, \mathbf{x}_{\text{prompt}}\big)
```

### 4. Difficulty-Aware Knowledge Distillation with Physicality Gate (Phase 4)

In Phase 4—the **exclusive Expert LLM phase**—complex reasoning traces from the largest available frontier Expert LLM $\mathcal{E}$ are selectively distilled into the Learner MoE $\mathcal{S}$ (`Qwen4-35B-A3B`) using a Physicality Gate $g_{\text{phys}}(x) \in \lbrace 0, 1 \rbrace$ that verifies 3D kinematic consistency and weights samples by difficulty $w_{\text{diff}}(x)$:

```math
\mathcal{L}_{\text{DA-KD}} = \mathbb{E}_{x \sim \mathcal{D}}\Big[\mathcal{L}_{\text{CE}}\big(\mathcal{S}(x), \mathbf{y}\big) + \alpha w_{\text{diff}}(x) g_{\text{phys}}(x)\mathcal{D}_{\text{distill}}\big(\mathcal{E}(x) \Vert \mathcal{S}(x)\big)\Big]
```

where $\mathcal{D}_{\text{distill}}$ supports either white-box top-$k$ logit / Spearman rank correlation (SRCC) distillation (local open-weight flagship MoE) or black-box sequence-level trace distillation (frontier API model).

---

## 5-Phase Roadmap

```mermaid
flowchart LR
    P1["Phase 1 (Now - Dec 2026)\nRender-Free Alignment (DS-GTA)\nNTU-120 | No LLM"] --> P2["Phase 2 (Q1-Q2 2027)\nDirect Skeleton-to-LLM\nQwen4-35B-A3B | NTU-120 + PKU-MMD"]
    P2 --> P3["Phase 3 (Q2-Q3 2027)\n4-Step Grounded MCoT\nQwen4-35B-A3B | Toyota Smarthome"]
    P3 --> P4["Phase 4 (Q4 2027)\nDifficulty-Aware KD (DA-KD)\nExclusive Expert -> Qwen4-35B-A3B"]
    P4 --> P5["Phase 5 (2028)\nCross-View, Sim & Edge\nEgo-Exo4D + Isaac Sim (>25 FPS)"]
```

### Master Execution Summary

| Phase | Timeline | Core Contribution | Canonical Models | Datasets / Environments | Status |
| :---: | :---: | :--- | :--- | :--- | :---: |
| **Phase 1** | Now – Dec 2026 | Label-free, render-free Dual-Stream Graph Token Alignment (`DS-GTA`, 24 tokens) | `MS-HyperTR-ST` + Frozen `DINOv2-L` & `SigLIP-L` *(Pretrain only; No LLM)* | `NTU RGB+D 120` (5 isolated splits) | **In Progress** |
| **Phase 2** | Q1 – Q2 2027 | Direct skeleton-to-LLM alignment & comprehensive ablations (no 3D→2D rendering) | Frozen Phase 1 Encoder + `Qwen4-35B-A3B` *(No Expert LLM)* | `NTU RGB+D 120` + `PKU-MMD` | Planned |
| **Phase 3** | Q2 – Q3 2027 | 4-Step Grounded MCoT physical verification & lightweight joint-retargeting adapter | Frozen Phase 1 Encoder + `Qwen4-35B-A3B` *(No Expert LLM)* | `Toyota Smarthome` (31 HOI classes) | Planned |
| **Phase 4** | Q4 2027 | Difficulty-Aware Knowledge Distillation (`DA-KD`) + Physicality Gate + 4-bit profiling | **Exclusive Expert LLM** (Frontier Local MoE `235B+` / API) → `Qwen4-35B-A3B` | Reused verified corpora (`NTU-120`, `PKU-MMD`, `Toyota Smarthome`) | Planned |
| **Phase 5** | 2028 | Cross-view occlusion resilience, Async Dual-Rate Engine (`>25 FPS`), closed-loop robotics | `Qwen4-35B-A3B` (TensorRT + INT4) on `Jetson AGX Orin / Thor` | `Ego-Exo4D` + `NVIDIA Isaac Sim` / `Open X-Embodiment` | Planned |

### Detailed Phase Scope & Governance Rules

<details>
<summary><strong>Phase 1 (Now – Dec 2026): Render-Free Representation Alignment (DS-GTA) — In Progress</strong></summary>

- **Scope:** Learn a compact, label-free 3D skeletal representation (`24` orthogonal part-grounded tokens) aligned directly to frozen visual-language manifolds (`DINOv2-Large` + `SigLIP-Large`) with **skeleton-only inference**.
- **Key Design Rules:**
  - Strictly **NO LLM** during training or inference.
  - Strictly **0 action labels** during pretraining; all visual backbones and projectors are discarded at test time.
  - Evaluated across 5 strictly isolated `NTU RGB+D 120` protocols (X-Sub, X-Set, SynSE 110/10, SynSE 96/24, and full-corpus capacity).
- **Results & Checkpoints:** *Coming Soon (Updated upon Phase 1 completion).*

</details>

<details>
<summary><strong>Phase 2 (Q1 – Q2 2027): Direct Skeleton-to-LLM Alignment & Benchmark Extension — Planned</strong></summary>

- **Scope:** Connect the frozen Phase 1 24-token kinematic encoder directly to the canonical sparse MoE Learner LLM (**`Qwen4-35B-A3B`**, ~3B active parameters/token) to outperform rendering-based MLLMs (`SkeletonLLM`) without 3D-to-2D rendering, accompanied by full architectural and component ablations.
- **Key Design Rules:**
  - Strictly **NO Expert LLM**.
  - Benchmarks extended to **`PKU-MMD`** (native Kinect v2 25-joint schema; official 46/5 & 39/12 splits) alongside `NTU RGB+D 120`.
- **Results & Checkpoints:** *Coming Soon (Pending Phase 2 Completion).*

</details>

<details>
<summary><strong>Phase 3 (Q2 – Q3 2027): 4-Step Grounded Multimodal Chain-of-Thought (Grounded MCoT) — Planned</strong></summary>

- **Scope:** Implement structured physical verification (*1. Actor & Object ID → 2. Action Understanding → 3. Spatial Grounding → 4. Physical Verification*) on **`Qwen4-35B-A3B`** to suppress spatial hallucinations in domestic human-object interaction (HOI), introducing a lightweight joint-retargeting adapter mapping external pose schemas to the 25-joint Kinect v2 representation.
- **Key Design Rules:**
  - Strictly **NO Expert LLM**.
  - Evaluated on **`Toyota Smarthome`** (31 daily HOI activities).
- **Results & Checkpoints:** *Coming Soon (Pending Phase 3 Completion).*

</details>

<details>
<summary><strong>Phase 4 (Q4 2027): Difficulty-Aware Knowledge Distillation (DA-KD) — Planned</strong></summary>

- **Scope:** **Exclusive Expert LLM phase** transferring high-complexity physical reasoning into **`Qwen4-35B-A3B`** (including 4-bit quantization profiling) via DA-KD gated by a Physicality Gate.
- **Key Design Rules:**
  - **Flexible Frontier Expert Policy (Decided at Execution Time):** Select the largest available frontier model at Phase 4 execution—either **(a)** a local open-weight flagship MoE (e.g., `235B+` MoE, enabling white-box top-$k$ logit / SRCC ranking distillation) or **(b)** the largest frontier open/closed-weight API model (sequence-level black-box trace distillation).
  - Reuses verified corpora from Phases 2 & 3 (`NTU-120`, `PKU-MMD`, `Toyota Smarthome`) with zero new dataset collection.
  - Benchmarked on lab GPU workstations (including RTX 3090 / 4070-class GPUs); embedded edge hardware is deferred strictly to Phase 5.
- **Results & Checkpoints:** *Coming Soon (Pending Phase 4 Completion).*

</details>

<details>
<summary><strong>Phase 5 (2028): Cross-View Generalization, Simulation & Real-Time Edge Deployment — Planned</strong></summary>

- **Scope:** Evaluate egocentric + exocentric occlusion resilience, implement the **Asynchronous Dual-Rate Inference Engine** (~3–5 FPS cached scene semantics + ~30–60 FPS continuous 3D pose, targeting **`>25 FPS`** via TensorRT + INT4 quantization), and validate closed-loop robotic execution.
- **Key Design Rules:**
  - Real-world cross-view benchmarking on **`Ego-Exo4D`** and closed-loop robotic simulation in **`NVIDIA Isaac Sim` / `Open X-Embodiment`**.
  - Target embedded edge hardware: **NVIDIA Jetson AGX Orin / Thor** (or contemporary edge hardware at deployment time).
- **Results & Checkpoints:** *Coming Soon (Pending Phase 5 Completion).*

</details>

---

## Publications

| Phase | Working / Target Title | Target Venue | Datasets | Status | Artifacts |
| :---: | :--- | :--- | :--- | :---: | :---: |
| **Phase 1** | *Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation* | **AROB / ISAROB 2027** | `NTU RGB+D 120` | `In Preparation` | Paper (TBD) · Slides (TBD) |
| **Phase 2** | *Direct Render-Free Skeleton-to-LLM Alignment with Sparse MoE* *(Working Title)* | **Refereed Journal #1** *(e.g., Springer Artificial Life and Robotics)* | `NTU-120` + `PKU-MMD` | `Planned (2027)` | TBD |
| **Phase 3** | *4-Step Grounded Multimodal Chain-of-Thought for Physically Verified Activity Reasoning* *(Working Title)* | **Int'l Conference / Journal #2** | `Toyota Smarthome` | `Planned (2027)` | TBD |
| **Phase 4** | *Difficulty-Aware Knowledge Distillation for Compact Embodied MoE Reasoning* *(Working Title)* | **Conference / Journal #3** | `NTU-120` + `PKU-MMD` + `Toyota Smarthome` | `Planned (2027)` | TBD |
| **Phase 5** | *Asynchronous Real-Time Cross-View Embodied Reasoning & Robotic Deployment* *(Working Title)* | **Capstone Journal & PhD Dissertation** | `Ego-Exo4D` + `Isaac Sim` / `Open X-Embodiment` | `Planned (2028)` | TBD |

---

## Repository Structure

High-level conceptual overview of the public-facing codebase modules:

```text
PGMT/
├── README.md                          # Project overview, formulation, and 5-phase PhD roadmap
├── environment.yml                    # Python & PyTorch dependency specification
├── models/                            # Render-free kinematic architectures (MS-HyperTR-ST, Query Pooler, Decoupled Heads)
├── data/                              # Multi-stream 3D skeleton dataset loaders & offline visual feature extractors
├── training/                          # Distributed label-free dual-manifold pretraining pipelines (Phase 1 -> Phase 5)
├── evaluation/                        # Frozen linear probe, k-NN, zero-shot (SynSE / open-vocab), & retrieval evaluators
└── docs/                              # Research context, conceptual diagrams, and publication artifacts
```

*(Note: During active Phase 1 development, core Python modules reside at the repository root and will be packaged into the modular structure above prior to public release.)*

---

## License

**Copyright © 2026 MD NURUL ISLAM. All Rights Reserved.**

> This repository is currently under active PhD research development. Source code and pretrained checkpoints are planned for open-source release upon publication of the corresponding phases.

---

## Citation

If you find this conceptual framework or future releases helpful for your research, please cite our upcoming Phase 1 work (details to be finalized upon publication):

```bibtex
@inproceedings{islam2027pgmt,
  title     = {Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation},
  author    = {Islam, MD Nurul},
  booktitle = {Proceedings of the International Symposium on Artificial Life and Robotics (AROB / ISAROB)},
  year      = {2027},
  note      = {In Preparation}
}
```

---

## Author

- **MD NURUL ISLAM** — PhD Candidate, Graduate School of Software and Information Science, Iwate Prefectural University
- **Homepage:** [https://nurulislam.me](https://nurulislam.me)
- **Google Scholar:** *Coming Soon (Placeholder)*
