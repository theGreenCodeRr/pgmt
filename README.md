<div align="center">

# PGMT: Pose-Grounded Multimodal Transformer

**A multi-phase PhD research framework for render-free 3D skeletal grounding, physically grounded reasoning, and real-time embodied AI.**

[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-DS--GTA--NTU120-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)
[![License](https://img.shields.io/badge/License-All_Rights_Reserved-6E7781?style=flat-square)](#license--dataset-notice)

**MD Nurul Islam**  
*Graduate School of Software and Information Science, Iwate Prefectural University*

[Overview](#project-overview) · [Roadmap & Phases](#research-roadmap--phases) · [Repository Layout](#repository-layout) · [Publications & Models](#publications--pretrained-models) · [Contact](#contact)

</div>

---

## Project Overview

This repository hosts the official PyTorch code and research progression for **PGMT (Pose-Grounded Multimodal Transformer)**, a multi-phase PhD project on real-time, render-free human-activity understanding for embodied AI.

Current multimodal and 3D action-understanding pipelines face three recurring bottlenecks when deployed in interactive physical environments. First, dense vision-language and vision-language-action models run at low frame rates (1–10 Hz), creating a temporal mismatch with fast 3D human joint motion (30–60 Hz). Second, many recent skeleton-to-LLM and 3D scene-reasoning approaches project sparse 3D geometry back into 2D RGB frames to leverage vision-language backbones, introducing heavy rendering latency and thousands of redundant visual tokens. Third, heavy multi-step reasoning loops inflate end-to-end latency and hinder real-time edge deployment (>25 FPS).

PGMT addresses these challenges through a **"Reason-Slower, React-Faster"** paradigm that decouples fast native 3D kinematic tokenization from higher-level semantic reasoning. Starting from a label-free, render-free 3D hypergraph encoder that condenses skeletal motion into **24 part-grounded graph tokens** (Phase 1), subsequent phases investigate efficiency, systematic ablations, and multi-tier hardware scaling (Phase 2), physically grounded reasoning (Phase 3), model compression and cross-tier distillation (Phase 4), and closed-loop embodied simulation and robotics deployment (Phase 5).

---

## Research Roadmap & Phases

| Phase | Research Focus | Status | Directory / Links |
| :---: | :--- | :---: | :--- |
| **Phase 1** | **DS-GTA:** Label-free, render-free dual-stream kinematic alignment (24 tokens, skeleton-only inference) | **Completed** | [`phase1/`](phase1/README.md) · [HF Weights](https://huggingface.co/greenCodeRr/DS-GTA-NTU120) |
| **Phase 2** | **Efficiency, Scaling & Extended Benchmarks:** Systematic ablations, cross-benchmark render-free evaluation, and multi-tier hardware profiling | In Progress | [`phase2/`](phase2/README.md) |
| **Phase 3** | **Physically Grounded Reasoning:** Structured spatial-kinematic reasoning over compact 3D tokens | Planned | *(Upcoming)* |
| **Phase 4** | **Compression & Distillation:** Cross-tier knowledge distillation and low-precision optimization for lightweight deployment | Planned | *(Upcoming)* |
| **Phase 5** | **Embodied Simulation & Robotics:** Real-time closed-loop simulation and edge robotics deployment (>25 FPS) | Planned | *(Upcoming)* |

<details open>
<summary><strong>Phase 1 — DS-GTA: Render-Free Representation Alignment (Completed)</strong></summary>

In Phase 1, we introduce **Dual-Stream Graph Token Alignment (`DS-GTA`)**, aligning a 4-channel 3D spatio-temporal hypergraph encoder (`MS-HyperTR-ST`, `28.47M` inference parameters) offline to frozen `DINOv2-ViT-L/14` and `SigLIP-L-384` encoders with zero action labels. At inference, all RGB frames, frozen visual encoders, and pretraining auxiliaries are discarded, leaving a 100% skeleton-only encoder emitting 24 part-grounded graph tokens.

- **Headline NTU RGB+D 120 Results:** `79.81%` X-Sub / `81.29%` X-Set frozen linear probe (`BN6144`); `68.47%` (`110/10`) and `43.80%` (`96/24`) official SynSE zero-shot accuracy; `25.41%` 120-way open-vocabulary ZSL (surpassing the `11.1×` larger frozen RGB `SigLIP-L` vision encoder); `6.90 ms` (`145.0 Hz`, `0.18 GB` VRAM, `85.64 GFLOPs`) single-clip inference on a consumer RTX 4070.
- **Documentation & Code:** [`phase1/README.md`](phase1/README.md) *(architecture, formulation, full benchmark tables, reproduction commands, and citation)*
- **Pretrained Weights:** <!-- HF_REPO_START -->[greenCodeRr/DS-GTA-NTU120](https://huggingface.co/greenCodeRr/DS-GTA-NTU120)<!-- HF_REPO_END -->
- **Paper & Slides:** AROB 2027 camera-ready manuscript and presentation slides *(links to be added upon proceedings publication)*.

</details>

<details>
<summary><strong>Phase 2 — Efficiency, Multi-Tier Scaling & Extended Benchmarks (In Progress)</strong></summary>

Phase 2 extends the render-free 24-token `DS-GTA` representation toward an extended journal study focused on efficiency, systematic component ablations, expanded zero-shot and cross-format skeleton benchmarks, and multi-tier hardware latency profiling across edge, consumer, and high-capacity compute tiers.

- **Directory:** [`phase2/README.md`](phase2/README.md)

</details>

<details>
<summary><strong>Phase 3 — Physically Grounded Reasoning (Planned)</strong></summary>

Phase 3 investigates structured, physically grounded multimodal reasoning directly over compact 3D kinematic tokens to suppress spatial hallucinations in complex human-object interaction without 3D-to-2D rendering.

</details>

<details>
<summary><strong>Phase 4 — Cross-Tier Distillation & Compression (Planned)</strong></summary>

Phase 4 explores cross-tier knowledge distillation and quantization to transfer high-capacity multimodal understanding into compact models suitable for latency-constrained edge systems.

</details>

<details>
<summary><strong>Phase 5 — Embodied Simulation & Edge Robotics Deployment (Planned)</strong></summary>

Phase 5 integrates real-time render-free human motion representations into closed-loop embodied simulation and physical edge robotics platforms targeting >25 FPS operation.

</details>

---

## Repository Layout

Each phase is organized as a self-contained directory with its own `README.md`, source code, evaluation scripts, and reproduction instructions:

```text
PGMT/
├── README.md          # Umbrella PGMT overview and 5-phase research roadmap
├── environment.yml    # Base Conda environment specification
├── phase1/            # Phase 1 (DS-GTA): self-contained code, evals, and phase1/README.md
└── phase2/            # Phase 2 (Efficiency, ablations & extended benchmarks): phase2/README.md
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
