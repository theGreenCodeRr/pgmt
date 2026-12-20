# Phase 2: Direct Render-Free Skeleton-to-LLM Alignment & Full Ablations

**Status:** **SCAFFOLD READY** (Upcoming — Q1–Q2 2027)

---

## Isolation Governance Rule

`phase2/` is **strictly isolated** from the locked `phase1/` codebase:
- **Never edit or mutate `phase1/` files** or locked `checkpoints/phase1/ds_gta/` weights.
- Copy any needed architectural components (e.g., `DSGTAInferenceModel`) or load exported Phase 1 checkpoints cleanly via file paths rather than coupling Phase 2 training logic into `phase1/`.

---

## Planned Scope

1. **Direct Compact MLLM Integration:**
   - Feed the frozen 24 part-grounded graph tokens `(B, 6, 4, 1024)` from `DS-GTA` directly into a compact sparse MoE LLM (`Qwen4-35B-A3B` / contemporary compact MLLM) without 3D-to-2D rendering (`0.0 ms` render overhead vs. `SkeletonLLM`'s `20.4 ms` and `~3,072` tokens).
2. **Full Pretraining Component Ablations (Journal Extension of AROB 2027):**
   - Isolate individual Phase 1 components: removing temporal motion-delta alignment (`L_Delta`), removing DINOv2 geometric alignment, removing MAMP/EMA kinematic self-supervision, comparing shared single-head vs. decoupled `Geo`/`Sem` heads, and `DS-GTA-Base` (`26.55M`) vs. `DS-GTA` (`28.47M`).
3. **Cross-Dataset Extension (`PKU-MMD`):**
   - Extend zero-shot and LLM-grounded evaluation from `NTU RGB+D 120` to `PKU-MMD` (native Kinect v2 25-joint schema; official `46/5` & `39/12` splits).
4. **Edge Robotics Deployment Preparation:**
   - Profile INT4/FP8 quantization and asynchronous dual-rate streaming (`>25 FPS` target) ahead of embedded edge validation.
