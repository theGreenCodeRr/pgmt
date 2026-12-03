# PGMT Phase 1 — Version 2 Forensic Diagnosis & Path 3 Redesign Log

> **Scope**: Strictly **Phase 1** (100% label-free visual-kinematic self-supervised pretraining on NTU RGB+D 120 using the existing 118 GB `offline_features/ntu/ntu_v2_shard_*.pt` shards).
> **Purpose**: Self-contained technical record of (1) the V1 baseline, (2) why the initial V2 training failed despite near-zero training loss, and (3) the exact **Path 3 Hybrid** redesign implemented across the `*_v2.py` codebase.

---

## 1. Verified Phase 1 — Version 1 Baseline

- **Pipeline**: `obsolete/v1_pipeline/` (`pgmt_split_architecture.py`, `dataset_split.py`, `train_split.py`, `eval_inductive.py`) + `obsolete/tmp_archive/extract_offline_features.py`.
- **Key traits**:
  - Full-frame `1920×1080` RGB resized to `384/336` (`/255.0` only, no mean/std normalization), `T=3`, randomly initialized frozen `fusion_projector` offline, single blind center patch `(12, 12)` (`dummy_anchors=0.5`).
  - Raw skeletons (no ghost-body filtering, no root-centering, `W=30`). `MS_HyperTR` had only `spatial_pos` (no `temporal_pos` or `subject_pos`).
  - Frame-level InfoNCE without same-video frame masking (created an irreducible `≥ ln(3) ≈ 1.10` false-negative floor across the 3 frames of each video).
- **Verified V1 Metrics**:
  - **X-Sub (ZSL=0)** (`logs/split_zsl0_13685.log`, `logs/split_zsl0_13952.log`, `logs/pgmt_split_eval_13844.log`):
    - Ep 250 Train Loss: `Geo = 1.6756`, `Sem = 2.0336`
    - Ep 240 Eval (`63,154` train / `50,926` test): **1-NN = `19.02%`**, **Linear Probe = `23.11%`** (`23.10%` in `13945.log`).
  - **X-Set (ZSL=0)** (`logs/split_zsl0_13686.log`, `logs/split_zsl0_13949.log`, `logs/pgmt_split_eval_13844.log`):
    - Ep 250 Train Loss: `Geo = 1.5734`, `Sem = 2.0158`
    - Ep 233 Eval (`54,514` train / `59,566` test): **1-NN = `15.18%`**, **Linear Probe = `23.36%`**.

---

## 2. Forensic Audit of Initial V2 Failure

### 2.1 Offline Shard Verification (Shards Are Healthy — Keep Them)
Auditing `offline_features/ntu/extraction_manifest_v2.json` and `ntu_v2_shard_000.pt`:
- **23 shards**, `114,453` unique samples, `120` classes, `0` duplicates, `0` NaN/Inf tensors, `0/200` skeleton retry mismatches.
- Proper SigLIP/DINOv2 mean/std normalization, person-cropped square union bbox, `T=6`, raw `6×6` spatial grids + native `24×24` key-joint tokens `[SpineBase(0), Head(3), LeftHand(7), RightHand(11)]`.

### 2.2 Symptom: Unrealistic Early Collapse & Severe Overfitting
In initial V2 logs (`logs/phase1_v2_14119.log` [`all_zsl0`], `logs/phase1_v2_14199.log` [`xsub_zsl0`], `logs/phase1_v2_14206.log` [`xset_zsl0`]):
- `GeoLoss` collapsed to `0.149` (`all`) / `0.403` (`xsub`) by **Epoch 5**, `0.036 / 0.069` by **Epoch 10**, and `0.0039 / 0.0040` by **Epoch 200**.
- `SemLoss` collapsed to `0.0658 / 0.0782` by **Epoch 50** and `0.0138 / 0.0130` by **Epoch 200**, with `logit_scale_sem` hitting the hard ceiling **`100.0`** by Epoch 50.
- Probing `xsub_zsl0` checkpoints on 16 train vs. 16 unseen-subject test clips from `ntu_v2_shard_000.pt` proved severe cross-subject overfitting after Epoch 50:

| `xsub_zsl0` Checkpoint | `scale_geo / scale_sem` | `TRAIN SEM` (`clipL` / `R@1`) | `TEST SEM` (`clipL` / `frmL` / `R@1`) | `TEST GEO` (`frmL` / `pos`) |
|---|---|---|---|---|
| **Epoch 5** | `18.7 / 20.7` | `0.547 / 100.0%` | `1.129 / 2.368 / 68.8%` | `0.044 / 0.824` |
| **Epoch 50** | `63.7 / 100.0` | `0.000 / 100.0%` | `0.252 / 0.856 / 87.5%` | `0.001 / 0.661` |
| **Epoch 200** | `74.2 / 100.0` | `0.000 / 100.0%` | **`0.584 / 1.296 / 62.5%`** | **`0.021 / 0.691`** |

### 2.3 Causal Intervention Proof (On `xsub_zsl0/epoch_50.pth`, 16 Unseen-Subject Test Clips)

| Intervention | `GEO` Clip Loss | `GEO` R@1 | `GEO` Pos Cos | `SEM` Clip Loss | `SEM` R@1 | `SEM` Pos Cos |
|---|---:|---:|---:|---:|---:|---:|
| **0. Unmodified Baseline** | `0.000` | `100.0%` | `0.661` | `0.252` | `87.5%` | `0.160` |
| **1. Zero `motion` stream** (`kin[:,:,2]=0`) | `0.000` | `100.0%` | `0.648` | `0.267` | `87.5%` | `0.158` |
| **2. Keep ONLY `motion` stream** | `5.996` | `12.5%` | `0.026` | `3.849` | `6.2%` | `0.095` |
| **3. Freeze all `W=30` frames to 1 static pose** | **`0.000`** | **`100.0%`** | **`0.624`** | `0.421` | **`93.8%`** | **`0.158`** |
| **4. Random 3D Yaw Rotation** (same action!) | **`4.351`** | **`62.5%`** | **`0.271`** | **`3.219`** | **`43.8%`** | **`0.087`** |
| **5. Visual: Zero DINOv2** | `0.823` | `81.2%` | `0.373` | `0.252` | `87.5%` | `0.160` |
| **6. Visual: Zero SigLIP (geo)** | **`0.002`** | **`100.0%`** | **`0.584`** | `0.252` | `87.5%` | `0.160` |
| **7. Scale skeleton `0.8×`** (same action!) | `0.424` | `93.8%` | `0.496` | **`1.626`** | **`62.5%`** | **`0.107`** |

### 2.4 Root Causes Identified (Data, Architecture, Equations & Bugs)

1. **Dead `motion` stream & static-pose shortcut**:
   - Measured stream standard deviations: `joints = 0.2796`, `bones = 0.0856`, `motion = 0.0204` (`13.7 : 4.2 : 1.0`, i.e., `188×` variance crush of `motion` when summed without per-stream `LayerNorm`).
   - `W=30` windows overlapped on **`99.21%`** of adjacent `T=6` anchors (`75.64%` overlapped `>50%`, median step = `11` frames, adjacent window cosine = `0.9456`).
   - `MS_HyperTR_V2` processed `T=6` windows independently (`B*T`) and mean-pooled at the end — mathematically blind to clip-level temporal direction (e.g., *sit down* vs. *stand up*).
2. **Two-sided visual shortcut collapse in Pathway A (`loss_geo`)**:
   - `DualStreamFusionProjector` (`6.30M` params) + `k_proj_geo` co-adapted freely with `MS_HyperTR_V2` onto static 3D camera-viewpoint/pose cues from DINOv2 (`dinov2_grid` has `0.9115` same-cam-setup cosine vs. `0.7601` same-action cosine), completely ignoring SigLIP (Intervention 6).
3. **Static visual confounders vs. Temporal-Delta breakthrough (Oracle Audit on `shard_000`, `N=2000`)**:
   - Static mean `siglip_global` achieved only **`12.20%` X-Sub 1-NN** (`36.6%` same-setup leakage) and **`13.42%` X-Set 1-NN** (`33.0%` same-subject leakage); `dinov2_cls` had `77.4%` same-setup leakage (`9.56%` 1-NN).
   - Taking the **temporal difference** (`t5 − t0`) on the *exact same shards* analytically cancels the dataset cone mean, static room/camera background, and subject clothing:
     - **`siglip_global (t5 − t0)`**: X-Sub 1-NN jumped **`2.5×` (`12.20% → 30.88%`)**, setup leakage dropped **`4.2×` (`36.6% → 8.8%`)**; X-Set 1-NN jumped **`2.3×` (`13.42% → 30.41%`)**, subject leakage dropped **`3.9×` (`33.0% → 8.4%`)**.
     - **`dinov2_joints s0 (t5 − t0)`**: X-Sub `20.11%` (`same_setup=7.7%`), X-Set `19.02%` (`same_subj=5.1%`).
4. **Three mathematical defects in initial `dual_level_infonce_loss`**:
   - **Degenerate masked frame loss**: Masking all other `T-1=5` frames of the same video gave zero intra-video temporal gradient (a time-constant embedding drove `loss_frame → 0` via clip-ID matching alone).
   - **`B=256 > 120` same-action false-negative conflict**: `88.16%` of anchors had `≥ 1` same-action clip forced into the negative denominator (average `2.125` per batch). Driving InfoNCE below `ln(3.125) ≈ 1.14` mathematically *required* breaking action invariance via viewpoint/anthropometry memorization.
   - **SigLIP visual cone-mean cancellation**: Raw `siglip_global` has `vv_off = 0.784`, yet pure InfoNCE pushed `g_sem` orthogonal to the cone mean (`gg_off = 0.015`, `pos_cos = 0.171` test, `scale_sem = 100.0`), breaking Zero-Shot alignment to `SiglipTextModel`.
5. **Implementation & pipeline bugs**:
   - `slurmFiles/eval_phase1_v2.slurm` pointed to nonexistent `checkpoints_phase1_v2/` instead of `checkpoints/phase1/`.
   - Per-shard `drop_last=True` discarded `6.64%` of X-Sub (`4,209` clips/ep) and `3.60%` of X-Set (`1,972` clips/ep).
   - Absent Subject 2 (`75.4%` of frames) was unmasked in `MS_HyperTR_V2` and `TemporalQueryPoolerV2`.
   - Uniform `weight_decay=0.05` was applied to `LayerNorm`, biases, positional embeddings, and `logit_scale`.
   - Train vs. eval temporal-pooling normalization order differed (`mean(norm(q_t))` in train vs. `norm(mean(q_t))` in eval).
   - Mid-window subject entry/exit created raw velocity spikes in `_compute_kinematic_physics`.

---

## 3. Implemented Path 3 Redesign (Hybrid 3D Skeleton SSL + De-Confounded Cross-Modal Grounding)

The downstream interface contract in `PGMTPhase1V2` (`encode_kinematics`, `(B, T, 4, 1024)` tokens, 44-token visual memory bank, `stage1_pretraining=False` LLM connector outputting `(B, T*4, llm_dim)`) is **100% preserved**.

### 3.1 `dataset_split_v2.py`
- **`window_size = 16`** (default): eliminates 99.2% window overlap and reduces `MS_HyperTR_V2` self-attention FLOPs & VRAM by **`3.52×`** (`(30/16)²`).
- **Exact `subject_mask` (`(T, W, S)` bool)** emitted alongside `kinematic_streams` + **boundary-safe motion** (zeroes frame-to-frame velocity spikes whenever a subject enters/exits mid-window).
- **Dual-View + Clean Skeleton Pipeline (`return_dual_views=True`)**:
  - `kinematic_streams` (clean): feeds stop-grad EMA teacher.
  - `kinematic_streams_mild` (yaw `±15°`, pitch/roll `±5°`, scale `0.9–1.1×`, noise `0.005`, temporal jitter `±2`): feeds cross-modal grounding heads without breaking 2D visual alignment.
  - `kinematic_streams_heavy` (**full 360° yaw**, pitch/roll `±15°`, **3D shear `±0.15`**, scale `0.8–1.2×`, noise `0.01`, chronological temporal jitter `±4`): feeds Skeleton-SSL invariance + MAMP motion prediction.

### 3.2 `pgmt_split_architecture_v2.py`
- **`MS_HyperTR_V2`**:
  - Added independent per-stream `LayerNorm` (`norm_joint`, `norm_bone`, `norm_motion`) before summation.
  - Added strict `src_key_padding_mask` for absent Subject 2 (with all-empty-frame Subject-0 safety fallback).
  - Replaced `nn.TransformerEncoderLayer` with explicit `PreNormTransformerBlock` (SDPA / FlashAttention via `nn.MultiheadAttention`) to avoid PyTorch's eval-mode C++ `_transformer_encoder_layer_fwd` fast-path BFloat16/Float32 dtype mismatch under `autocast` when hooks are not attached.
  - Added learnable `mask_token` and MAMP random spatiotemporal masking (`mask_ratio = 0.5` strictly on valid subject tokens).
- **`TemporalQueryPoolerV2`**: passes `key_padding_mask` derived from `subject_mask`.
- **`ClipTemporalTransformer` (NEW)**: 2-layer Pre-Norm Transformer across `(B, T*Q, D)` = 24 tokens with learnable `frame_pos_embed`, giving full clip-level directional awareness ($t_0 \to t_5$) while preserving exact `(B, T, 4, 1024)` output shape.
- **`KinematicEMATeacher` (NEW)**: momentum EMA mirror of `kinematic_encoder`, `temporal_pooler`, `clip_temporal`, and `ssl_projector` (kept outside DDP, cosine momentum `0.996 → 0.9995`).
- **Skeleton-SSL Heads**: `ssl_projector` (`1024→2048→512`), `ssl_predictor` (`512→1024→512`), `mamp_motion_head` (`256→256→3`).
- **`DualStreamFusionProjector`**: added `Dropout(0.2)` and **modality dropout (`p = 0.25`, randomly zeroing SigLIP or DINOv2 per frame, never both)** so SigLIP cannot be ignored.
- **Pathway A Target**: re-weighted to **`0.8 * key_joints + 0.2 * grid`** (down-weighting the `0.91` setup-biased grid mean).
- **Tight Temperature Cap**: `logit_scale_geo`, `logit_scale_sem`, `logit_scale_delta` clamped to **`[1.0, 20.0]`** (`max = log(20.0)`).

### 3.3 `train_phase1_v2.py`
- **Unified 6-Term Label-Free Objective**:
  $$\mathcal{L} = 1.5\,\mathcal{L}_{\text{EMA-BYOL}} + 0.5\,\mathcal{L}_{\text{VICReg}} + 1.0\,\mathcal{L}_{\text{MAMP}} + w_{\text{sem}}\big(1.0\,\mathcal{L}_{\text{sem}} + 1.0\,\mathcal{L}_{\Delta\text{-vis}}\big) + 0.5\,\mathcal{L}_{\text{geo}}$$
  1. `compute_ema_byol_loss`: heavy→EMA clip + frame & mild→EMA clip cosine prediction (**zero false negatives**, enforces 360° yaw/shear/scale invariance).
  2. `compute_vicreg_loss`: variance hinge + off-diagonal covariance penalty across global DDP batch (**zero collapse, zero false negatives**).
  3. `compute_mamp_motion_loss`: Smooth-L1 on clip-RMS-normalized 3D velocity at 50% masked valid tokens of `kin_heavy`.
  4. `compute_semantic_loss`: `2.0 * (1 − cos)` direct cone alignment + `0.5 *` soft-affinity InfoNCE (softened via frozen `siglip_global` temporal-delta affinities, `α = 0.25`, `s ≤ 20`).
  5. `compute_temporal_delta_loss`: aligns multi-scale ordered clip deltas (`mid−early`, `late−mid`, `late−early`) to frozen `siglip_global` deltas (`0.6`) and frozen `dinov2_joints` deltas (`0.4`).
  6. `compute_geometric_loss`: clip-level InfoNCE (`s ≤ 20`) + true intra-video frame-residual cosine alignment (`v_t − v_mean` ↔ `g_t − g_mean`).
- **Optimizer & Data Hygiene**:
  - 4 AdamW param groups: `wd = 0.0` on norms/biases/pos/queries/`logit_scale`; **`0.3×` LR multiplier** on visual-side layers (`fusion_projector`, `k_proj_geo`, `norm_kv_geo`, `grid_pos_embed`, `joint_role_embed`).
  - `drop_last=False` with `DistributedSampler(..., drop_last=False)` recovers the `6.64%` dropped X-Sub samples/epoch.
  - Default `100` epochs (`lr_warmup=5`, `sem_warmup=10` ramping `0.3→1.0`).
- **Live Validation & Shortcut Diagnostic Probe (`--val_every 5`)**:
  - Evaluates shard 000 every 5 epochs and logs `1-NN(BB)`, `1-NN(Fused)`, `SemPosCos`, `DeltaR@1(256)`, `MotionSens`, and `eRank`; saves `best_val.pth` automatically alongside `latest.pth` and `epoch_N.pth`.

### 3.4 Eval Scripts & SLURM Configs
- `eval_inductive_v2.py`: reads `window_size` from checkpoint, supports `--use_ema`, passes `subject_mask`, matches training frame-normalization-before-temporal-pooling, evaluates all 4 spaces (`Backbone`, `Fused`, `Geo`, `Sem`).
- `eval_zeroshot_splits_v2.py`: reads `window_size` from checkpoint, passes `subject_mask`, matches training frame-normalization-before-temporal-pooling.
- `slurmFiles/pgmt_phase1_v2.slurm`: updated to `EPOCHS=100`, `WINDOW_SIZE=16`.
- `slurmFiles/eval_phase1_v2.slurm`: fixed checkpoint directory from `checkpoints_phase1_v2/` → `checkpoints/phase1/` (pointing to `best_val.pth` / `latest.pth`).

---

## 4. What Healthy Path 3 Training Should Look Like

When monitoring future training logs (`logs/phase1_v2_*.log`), verify these health indicators:
- **Losses decrease steadily across Epochs 1–100** (no Epoch-5 collapse to `0.004`; `Geo` and `Sem` stay well-calibrated with `Scales(G/S/D) <= 20.0`).
- **`SemPosCos` climbs to `> 0.70–0.85`** (confirming SigLIP cone alignment is fixed, unlike old `0.17`).
- **`MotionSens` stays clearly `> 0.05`** (confirming the `motion` stream is actively used, unlike old `~0.002`).
- **`eRank` stays healthy (`> 40–100+` on 512 test clips)** (confirming no dimensional collapse).
- **`VAL 1-NN(BB)` and `DeltaR@1(256)` climb steadily** across epochs without turning downward after Epoch 50.
