<div align="center">

# PGMT: Pose-Grounded Multimodal Transformer

**A multi-phase PhD research framework for render-free 3D skeletal grounding, physically verified reasoning, and real-time embodied AI.**

[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-DS--GTA--NTU120-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-6E7781?style=flat-square)](#license--dataset-notice)

**MD Nurul Islam**  
*Graduate School of Software and Information Science, Iwate Prefectural University*

[Overview](#project-overview) · [Roadmap & Phases](#research-roadmap--phases) · [Repository Layout](#repository-layout) · [Publications & Models](#publications--pretrained-models) · [Contact](#contact)

</div>

---

## Project Overview

This repository hosts the official PyTorch code and research progression for **PGMT (Pose-Grounded Multimodal Transformer)**, a multi-phase PhD project on real-time, physically grounded human-activity understanding for embodied AI.

Current vision-language models (VLMs), vision-language-action (VLA) models, and skeleton-to-LLM pipelines face three recurring bottlenecks when deployed in interactive physical environments. First, dense multimodal models run at low frame rates (1–10 Hz), creating a temporal mismatch with fast 3D human joint motion (30–60 Hz). Second, monolithic pixel models lack explicit 3D skeletal topology and are sensitive to background clutter, whereas recent skeleton-to-LLM methods project sparse 3D skeletons back into 2D RGB video frames—reintroducing rendering latency and thousands of redundant visual tokens. Third, unconstrained chain-of-thought reasoning and multi-turn LLM loops inflate latency and hinder real-time edge deployment (>25 FPS).

PGMT addresses these issues through a **"Reason-Slower, React-Faster"** architecture that separates slow scene semantics (~3–5 Hz) from fast 3D skeletal kinematics (~30–60 Hz). Starting from a render-free, label-free 3D hypergraph encoder that condenses skeletal motion into **24 part-grounded graph tokens** (Phase 1), subsequent phases bridge those tokens directly to compact sparse Mixture-of-Experts (MoE) LLMs (Phase 2), enforce structured physical verification through Grounded Multimodal Chain-of-Thought (Phase 3), distill high-complexity reasoning via Difficulty-Aware Knowledge Distillation (Phase 4), and validate cross-view occlusion resilience and embedded edge deployment (Phase 5).

---

## Research Roadmap & Phases

| Phase | Title & Focus | Datasets / Environments | Status | Directory / Links |
| :---: | :--- | :--- | :---: | :--- |
| **Phase 1** | **DS-GTA:** Label-free, render-free dual-stream kinematic alignment (24 tokens, no LLM) | `NTU RGB+D 120` | **Completed** | [`phase1/`](phase1/README.md) · [HF Weights](https://huggingface.co/greenCodeRr/DS-GTA-NTU120) |
| **Phase 2** | **Direct Skeleton-to-LLM Alignment:** Compact MoE LLM bridge & component ablations | `NTU RGB+D 120`, `PKU-MMD` | In Progress | [`phase2/`](phase2/README.md) |
| **Phase 3** | **Grounded MCoT:** 4-step physical verification & joint-retargeting adapter | `Toyota Smarthome` | Planned | *(Upcoming)* |
| **Phase 4** | **DA-KD:** Difficulty-aware knowledge distillation with a Physicality Gate | Phases 2–3 corpora | Planned | *(Upcoming)* |
| **Phase 5** | **Cross-View, Sim & Edge:** Occlusion resilience & >25 FPS edge deployment | `Ego-Exo4D`, `NVIDIA Isaac Sim` | Planned | *(Upcoming)* |

<details open>
<summary><strong>Phase 1 — DS-GTA: Render-Free Representation Alignment (Completed)</strong></summary>

In Phase 1, we introduce **Dual-Stream Graph Token Alignment (`DS-GTA`)**, aligning a 4-channel 3D spatio-temporal hypergraph encoder (`MS-HyperTR-ST`, `28.47M` inference parameters) offline to frozen `DINOv2-ViT-L/14` and `SigLIP-L-384` encoders with zero action labels. At inference, all RGB frames, frozen visual encoders, and pretraining auxiliaries are discarded, leaving a 100% skeleton-only encoder emitting 24 part-grounded graph tokens.

- **Headline NTU RGB+D 120 Results:** `79.81%` X-Sub / `81.29%` X-Set frozen linear probe (`BN6144`); `68.47%` (`110/10`) and `43.80%` (`96/24`) official SynSE zero-shot accuracy; `25.41%` 120-way open-vocabulary ZSL (surpassing the `11.1×` larger frozen RGB `SigLIP-L` vision encoder); `6.90 ms` (`145.0 Hz`, `0.18 GB` VRAM, `85.64 GFLOPs`) single-clip inference on a consumer RTX 4070.
- **Documentation & Code:** [`phase1/README.md`](phase1/README.md) *(architecture, formulation, full benchmark tables, reproduction commands, and citation)*
- **Pretrained Weights:** <!-- HF_REPO_START -->[greenCodeRr/DS-GTA-NTU120](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)<!-- HF_REPO_END -->
- **Paper & Slides:** AROB 2027 camera-ready manuscript and presentation slides *(links to be added upon proceedings publication)*.

</details>

<details>
<summary><strong>Phase 2 — Direct Skeleton-to-LLM Alignment & Benchmark Extension (In Progress)</strong></summary>

Phase 2 connects the 24 part-grounded tokens from Phase 1 directly to a compact sparse MoE LLM (`Qwen4-35B-A3B`) for skeleton-grounded reasoning without 3D-to-2D rendering. It also completes systematic pretraining component ablations and extends evaluation from `NTU RGB+D 120` to `PKU-MMD` (`46/5` and `39/12` splits).

- **Directory:** [`phase2/README.md`](phase2/README.md)

</details>

<details>
<summary><strong>Phase 3 — 4-Step Grounded Multimodal Chain-of-Thought (Planned)</strong></summary>

Phase 3 enforces a structured four-step physical reasoning protocol (*Actor & Object Identification → Action Understanding → Spatial Grounding → Physical Verification*) to suppress spatial hallucinations in domestic human-object interaction, introducing a lightweight joint-retargeting adapter evaluated on `Toyota Smarthome`.

</details>

<details>
<summary><strong>Phase 4 — Difficulty-Aware Knowledge Distillation (Planned)</strong></summary>

Phase 4 distills complex physical reasoning from a frontier LLM into the compact sparse MoE model using Difficulty-Aware Knowledge Distillation (`DA-KD`) gated by a Physicality Gate, evaluated on verified corpora from Phases 2–3 alongside 4-bit quantization profiling.

</details>

<details>
<summary><strong>Phase 5 — Cross-View Generalization, Simulation & Edge Deployment (Planned)</strong></summary>

Phase 5 evaluates cross-view (egocentric and exocentric) occlusion resilience on `Ego-Exo4D`, validates closed-loop robotic execution in `NVIDIA Isaac Sim` / `Open X-Embodiment`, and profiles an asynchronous dual-rate engine (`>25 FPS` via TensorRT and INT4) on embedded edge hardware (NVIDIA Jetson AGX Orin / Thor).

</details>

---

## Repository Layout

Each phase is organized as a self-contained directory with its own `README.md`, source code, evaluation scripts, and reproduction instructions:

```text
PGMT/
├── README.md          # Umbrella PGMT overview and 5-phase research roadmap
├── environment.yml    # Base Conda environment specification
├── phase1/            # Phase 1 (DS-GTA): self-contained code, evals, and phase1/README.md
└── phase2/            # Phase 2 (Compact MLLM integration & ablations): phase2/README.md
```

---

## Publications & Pretrained Models

- **AROB 2027 (Phase 1):** *Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation*, MD Nurul Islam, Hirokazu Madokoro, and Stephanie Nix — [`phase1/README.md`](phase1/README.md) · [Hugging Face Weights (`greenCodeRr/DS-GTA-NTU120`)](https://huggingface.co/greenCodeRr/DS-GTA-NTU120) *(paper PDF and slides link pending proceedings publication)*.

---

## License & Dataset Notice

- **Code License:** Copyright © 2026 MD Nurul Islam. All Rights Reserved.
- **Datasets:** Benchmark datasets (including NTU RGB+D 120) are not redistributed in this repository; users must obtain them directly from their respective providers under their academic licenses.

---

## Contact

- **MD Nurul Islam** — PhD Candidate, Graduate School of Software and Information Science, Iwate Prefectural University
- **Homepage:** https://nurulislam.me
