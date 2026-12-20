#!/usr/bin/env python3
"""
Consumer-GPU (RTX 4070) BF16 Latency, Peak VRAM & Hardware-Independent GFLOPs Profiler
for the 28.47M Inference-Only PGMTPhase1V3 Learner (DS-GTA V3).

Strict Guardrails:
  - Read-only on checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth
  - Drops all pretraining-only auxiliary modules (10.55M) before GPU profiling so
    Peak VRAM and GFLOPs reflect the exact 28.47M deployed learner.
  - Zero modifications to V2 files, KB/, README.md, publications/AROB27/, or running jobs.
"""

import argparse
import gc
import logging
import os
import socket
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from phase1.architecture import PGMTPhase1V3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# Official Kinect v2 24 directed bone pairs (Target -> Source) matching phase1/dataset.py
BONE_PAIRS = (
    (1, 0), (20, 1), (2, 20), (3, 2), (20, 4), (4, 5), (5, 6), (6, 7),
    (20, 8), (8, 9), (9, 10), (10, 11), (0, 12), (12, 13), (13, 14),
    (14, 15), (0, 16), (16, 17), (17, 18), (18, 19), (22, 21),
    (7, 22), (24, 23), (11, 24),
)


class InferenceLearnerV3(nn.Module):
    """Exact 28.47M inference-only learner (pretraining auxiliary modules stripped)."""

    def __init__(self, full_model: PGMTPhase1V3):
        super().__init__()
        self.kinematic_encoder = full_model.kinematic_encoder
        self.temporal_pooler = full_model.temporal_pooler
        self.clip_temporal = full_model.clip_temporal
        self.geo_head = full_model.geo_head
        self.sem_head = full_model.sem_head

    def forward(self, kin_4stream: torch.Tensor, subject_mask: torch.Tensor):
        safe_kin = torch.nan_to_num(kin_4stream, nan=0.0, posinf=0.0, neginf=0.0)
        enc_out = self.kinematic_encoder(safe_kin, subject_mask=subject_mask, asymmetric_mask=False)
        pooled = self.temporal_pooler(enc_out["part_tokens"], enc_out["safe_mask"], w_vis_idx=None)
        q_graph = self.clip_temporal(pooled)  # (B, T=6, Q=4, D=1024) -> 24 tokens
        B, T, Q, D = q_graph.shape
        q_flat = q_graph.view(B * T, Q, D)
        q_geo = self.geo_head(q_flat)
        q_sem = self.sem_head(q_flat)
        return q_geo, q_sem, q_graph


_BONE_IDX_CACHE = {}


def build_4stream_from_raw_3d(raw_3d: torch.Tensor) -> torch.Tensor:
    """
    Convert realistic raw 3D skeleton input (B, T=6, W=20, S=2, V=25, 3) into
    the 4 synchronized kinematic streams (B, T=6, 4, W=20, S=2, V=25, 3):
      0: Joints, 1: Bones, 2: Joint Velocity, 3: Bone Velocity.
    """
    dev = raw_3d.device
    if dev not in _BONE_IDX_CACHE:
        _BONE_IDX_CACHE[dev] = (
            torch.tensor([p[0] for p in BONE_PAIRS], device=dev, dtype=torch.long),
            torch.tensor([p[1] for p in BONE_PAIRS], device=dev, dtype=torch.long),
        )
    tgt_idx, src_idx = _BONE_IDX_CACHE[dev]
    joints = raw_3d
    bones = torch.zeros_like(joints)
    bones[..., tgt_idx, :] = joints[..., tgt_idx, :] - joints[..., src_idx, :]

    jvel = torch.zeros_like(joints)
    jvel[:, :, 1:] = joints[:, :, 1:] - joints[:, :, :-1]

    bvel = torch.zeros_like(bones)
    bvel[:, :, 1:] = bones[:, :, 1:] - bones[:, :, :-1]

    return torch.stack([joints, bones, jvel, bvel], dim=2)


def load_inference_learner(ckpt_path: str, use_ema: bool = True):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    win = int(ckpt.get("window_size", 20))
    ep = ckpt.get("epoch", "?")
    full_model = PGMTPhase1V3(vis_dim=1024, grid_tokens=36, window_size=win, stage1_pretraining=True)
    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    clean = {k.replace("_orig_mod.", "", 1).replace("module.", "", 1): v for k, v in sd.items()}
    full_model.load_state_dict(clean, strict=False)
    ema_loaded = False
    ema_key = "ema_" + "teacher"
    if use_ema and isinstance(ckpt, dict) and ema_key in ckpt:
        full_model.load_state_dict(ckpt[ema_key], strict=False)
        ema_loaded = True

    learner = InferenceLearnerV3(full_model)
    del full_model, ckpt, sd, clean
    gc.collect()
    return learner, win, ep, ema_loaded


def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


@torch.inference_mode()
def time_cuda_fn(fn, device: torch.device, warmup: int = 50, iters: int = 200):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    times = np.empty(iters, dtype=np.float64)
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    for i in range(iters):
        s_ev.record()
        fn()
        e_ev.record()
        torch.cuda.synchronize(device)
        times[i] = s_ev.elapsed_time(e_ev)
    return float(times.mean()), float(times.std())


@torch.no_grad()
def measure_gflops(fn) -> float:
    with FlopCounterMode(display=False) as fc:
        fn()
    return float(fc.get_total_flops()) / 1e9


def main():
    parser = argparse.ArgumentParser(description="Consumer GPU Latency, VRAM & GFLOPs Profiler (DS-GTA V3)")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="/nashome/nurul/PGMT_Code/checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth",
    )
    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required."
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_props = torch.cuda.get_device_properties(0)
    total_vram_gb = gpu_props.total_memory / (1024.0 ** 3)
    host = socket.gethostname()

    logger.info("=" * 96)
    logger.info(" CONSUMER-GPU BF16 LATENCY, PEAK VRAM & GFLOPs PROFILE (DS-GTA V3 INFERENCE LEARNER)")
    logger.info(f" Host={host} | GPU={gpu_name} ({total_vram_gb:.2f} GB) | PyTorch={torch.__version__} | CUDA={torch.version.cuda}")
    logger.info(f" Checkpoint={args.ckpt}")
    logger.info("=" * 96)

    learner, win_size, ep, ema_loaded = load_inference_learner(args.ckpt, use_ema=args.use_ema)
    learner = learner.to(device).eval().requires_grad_(False)

    p_enc = count_params(learner.kinematic_encoder)
    p_pool = count_params(learner.temporal_pooler)
    p_clip = count_params(learner.clip_temporal)
    p_geo = count_params(learner.geo_head)
    p_sem = count_params(learner.sem_head)
    p_tot = count_params(learner)

    logger.info(f"[*] Loaded Inference-Only Learner (Epoch={ep}, EMA={ema_loaded}, W={win_size})")
    logger.info(f"    MS_HyperTR_ST_V3          : {p_enc:>10,d} ({p_enc/1e6:5.2f}M)")
    logger.info(f"    PartAwareQueryPoolerV3    : {p_pool:>10,d} ({p_pool/1e6:5.2f}M)")
    logger.info(f"    ClipTemporalTransformerV3 : {p_clip:>10,d} ({p_clip/1e6:5.2f}M)")
    logger.info(f"    geo_head + sem_head       : {p_geo+p_sem:>10,d} ({(p_geo+p_sem)/1e6:5.2f}M) [Geo={p_geo/1e6:.2f}M, Sem={p_sem/1e6:.2f}M]")
    logger.info(f"    TOTAL INFERENCE LEARNER   : {p_tot:>10,d} ({p_tot/1e6:5.2f}M)")

    # Cached normalized 120-class semantic prototypes
    torch.manual_seed(42)
    txt_120 = F.normalize(torch.randn(120, 1024, device=device, dtype=torch.float32), p=2, dim=-1)

    # -----------------------------------------------------------------
    # 1. HARDWARE-INDEPENDENT COMPUTE (GFLOPs at B = 1)
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 1: HARDWARE-INDEPENDENT COMPUTE (B = 1 GFLOPs via FlopCounterMode)")
    logger.info("=" * 96)

    raw_b1 = torch.randn(1, 6, win_size, 2, 25, 3, device=device, dtype=torch.float32) * 0.2
    kin_b1 = build_4stream_from_raw_3d(raw_b1)
    smask_b1 = torch.ones(1, 6, win_size, 2, device=device, dtype=torch.bool)

    with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        enc_out_b1 = learner.kinematic_encoder(kin_b1, subject_mask=smask_b1, asymmetric_mask=False)
        pooled_b1 = learner.temporal_pooler(enc_out_b1["part_tokens"], enc_out_b1["safe_mask"], w_vis_idx=None)
        q_graph_b1 = learner.clip_temporal(pooled_b1)
        q_flat_b1 = q_graph_b1.view(6, 4, 1024)
        q_sem_b1 = learner.sem_head(q_flat_b1)
        z_sem_b1 = F.normalize(F.normalize(q_sem_b1.mean(dim=1).float(), p=2, dim=-1).view(1, 6, -1).mean(dim=1), p=2, dim=-1)

    def _flops_enc():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            return learner.kinematic_encoder(kin_b1, subject_mask=smask_b1, asymmetric_mask=False)

    def _flops_pool():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            return learner.temporal_pooler(enc_out_b1["part_tokens"], enc_out_b1["safe_mask"], w_vis_idx=None)

    def _flops_clip():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            return learner.clip_temporal(pooled_b1)

    def _flops_heads():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            return learner.geo_head(q_flat_b1), learner.sem_head(q_flat_b1)

    def _flops_match120():
        return (z_sem_b1 @ txt_120.T).argmax(dim=-1)

    def _flops_e2e():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            return learner(kin_b1, smask_b1)

    def _flops_e2e_zsl():
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, q_sem, _ = learner(kin_b1, smask_b1)
        z_s = F.normalize(F.normalize(q_sem.mean(dim=1).float(), p=2, dim=-1).view(1, 6, -1).mean(dim=1), p=2, dim=-1)
        return (z_s @ txt_120.T).argmax(dim=-1)

    g_enc = measure_gflops(_flops_enc)
    g_pool = measure_gflops(_flops_pool)
    g_clip = measure_gflops(_flops_clip)
    g_heads = measure_gflops(_flops_heads)
    g_match = measure_gflops(_flops_match120)
    g_e2e = measure_gflops(_flops_e2e)
    g_e2e_zsl = measure_gflops(_flops_e2e_zsl)
    g_sum = g_enc + g_pool + g_clip + g_heads

    logger.info(f"  MS_HyperTR_ST_V3 (13.35M)                 : {g_enc:8.4f} GFLOPs ({100.0*g_enc/g_e2e:5.2f}%)")
    logger.info(f"  PartAwareQueryPoolerV3 (4.60M)            : {g_pool:8.4f} GFLOPs ({100.0*g_pool/g_e2e:5.2f}%)")
    logger.info(f"  ClipTemporalTransformerV3 (6.31M)         : {g_clip:8.4f} GFLOPs ({100.0*g_clip/g_e2e:5.2f}%)")
    logger.info(f"  geo_head + sem_head (4.21M)               : {g_heads:8.4f} GFLOPs ({100.0*g_heads/g_e2e:5.2f}%)")
    logger.info(f"  Sum of Modules                            : {g_sum:8.4f} GFLOPs")
    logger.info(f"  End-to-End Skeleton-Only (28.47M)         : {g_e2e:8.4f} GFLOPs")
    logger.info(f"  Cached 120-Way Semantic Matching          : {g_match:8.6f} GFLOPs ({g_match*1e3:.4f} MFLOPs)")
    logger.info(f"  Total Skeleton + Cached 120-Way ZSL       : {g_e2e_zsl:8.4f} GFLOPs")

    # -----------------------------------------------------------------
    # 2. WARMED BF16 LATENCY & PEAK VRAM PROFILING (B = 1 & B = 64)
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(f" SECTION 2: WARMED BF16 LATENCY & PEAK VRAM ({gpu_name}, {args.warmup} Warmup + {args.iters} Timed)")
    logger.info("=" * 96)

    # Dedicated GPU clock thermal/boost stabilization before any timing
    with torch.inference_mode():
        for _ in range(100):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = learner(kin_b1, smask_b1)
    torch.cuda.synchronize(device)

    for bs in (1, 64):
        torch.cuda.empty_cache()
        raw_3d = torch.randn(bs, 6, win_size, 2, 25, 3, device=device, dtype=torch.float32) * 0.2
        kin = build_4stream_from_raw_3d(raw_3d)
        smask = torch.ones(bs, 6, win_size, 2, device=device, dtype=torch.bool)

        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            enc_out = learner.kinematic_encoder(kin, subject_mask=smask, asymmetric_mask=False)
            pooled = learner.temporal_pooler(enc_out["part_tokens"], enc_out["safe_mask"], w_vis_idx=None)
            q_graph = learner.clip_temporal(pooled)
            q_flat = q_graph.view(bs * 6, 4, 1024)
            q_sem = learner.sem_head(q_flat)
            z_sem = F.normalize(F.normalize(q_sem.mean(dim=1).float(), p=2, dim=-1).view(bs, 6, -1).mean(dim=1), p=2, dim=-1)

        def f_prep():
            return build_4stream_from_raw_3d(raw_3d)

        def f_enc():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return learner.kinematic_encoder(kin, subject_mask=smask, asymmetric_mask=False)

        def f_pool():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return learner.temporal_pooler(enc_out["part_tokens"], enc_out["safe_mask"], w_vis_idx=None)

        def f_clip():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return learner.clip_temporal(pooled)

        def f_heads():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return learner.geo_head(q_flat), learner.sem_head(q_flat)

        def f_match120():
            return (z_sem @ txt_120.T).argmax(dim=-1)

        def f_e2e():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return learner(kin, smask)

        def f_e2e_from_raw():
            k4 = build_4stream_from_raw_3d(raw_3d)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return learner(k4, smask)

        def f_e2e_zsl120():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, qs, _ = learner(kin, smask)
            zs = F.normalize(F.normalize(qs.mean(dim=1).float(), p=2, dim=-1).view(bs, 6, -1).mean(dim=1), p=2, dim=-1)
            return (zs @ txt_120.T).argmax(dim=-1)

        def f_e2e_zsl120_from_raw():
            k4 = build_4stream_from_raw_3d(raw_3d)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, qs, _ = learner(k4, smask)
            zs = F.normalize(F.normalize(qs.mean(dim=1).float(), p=2, dim=-1).view(bs, 6, -1).mean(dim=1), p=2, dim=-1)
            return (zs @ txt_120.T).argmax(dim=-1)

        # Measure clean Peak VRAM for E2E Skeleton-Only (drop precomputed intermediates first)
        del enc_out, pooled, q_graph, q_flat, q_sem, z_sem
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m_e2e, s_e2e = time_cuda_fn(f_e2e, device, warmup=args.warmup, iters=args.iters)
        peak_e2e_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

        torch.cuda.reset_peak_memory_stats(device)
        m_e2ez, s_e2ez = time_cuda_fn(f_e2e_zsl120, device, warmup=args.warmup, iters=args.iters)
        peak_e2ez_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

        m_prep, s_prep = time_cuda_fn(f_prep, device, warmup=args.warmup, iters=args.iters)

        # Recompute intermediates for matching (and per-module breakdown at B = 1)
        with torch.inference_mode(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            enc_out = learner.kinematic_encoder(kin, subject_mask=smask, asymmetric_mask=False)
            pooled = learner.temporal_pooler(enc_out["part_tokens"], enc_out["safe_mask"], w_vis_idx=None)
            q_graph = learner.clip_temporal(pooled)
            q_flat = q_graph.view(bs * 6, 4, 1024)
            q_sem = learner.sem_head(q_flat)
            z_sem = F.normalize(F.normalize(q_sem.mean(dim=1).float(), p=2, dim=-1).view(bs, 6, -1).mean(dim=1), p=2, dim=-1)

        m_m120, s_m120 = time_cuda_fn(f_match120, device, warmup=args.warmup, iters=args.iters)

        rows = []
        if bs == 1:
            m_enc, s_enc = time_cuda_fn(f_enc, device, warmup=args.warmup, iters=args.iters)
            m_pool, s_pool = time_cuda_fn(f_pool, device, warmup=args.warmup, iters=args.iters)
            m_clip, s_clip = time_cuda_fn(f_clip, device, warmup=args.warmup, iters=args.iters)
            m_hds, s_hds = time_cuda_fn(f_heads, device, warmup=args.warmup, iters=args.iters)
            m_raw_e2e, s_raw_e2e = time_cuda_fn(f_e2e_from_raw, device, warmup=args.warmup, iters=args.iters)
            m_raw_e2ez, s_raw_e2ez = time_cuda_fn(f_e2e_zsl120_from_raw, device, warmup=args.warmup, iters=args.iters)
            rows.extend([
                ("MS_HyperTR_ST_V3 (13.35M)", m_enc, s_enc),
                ("PartAwareQueryPoolerV3 (4.60M)", m_pool, s_pool),
                ("ClipTemporalTransformerV3 (6.31M)", m_clip, s_clip),
                ("geo_head + sem_head (4.21M)", m_hds, s_hds),
            ])

        rows.extend([
            ("Cached 120-Way Semantic Matching", m_m120, s_m120),
            ("Raw 3D -> 4-Stream Kinematic Prep", m_prep, s_prep),
            ("End-to-End Skeleton-Only (28.47M)", m_e2e, s_e2e),
            ("Total Skeleton + Cached 120-Way ZSL", m_e2ez, s_e2ez),
        ])
        if bs == 1:
            rows.extend([
                ("E2E Skel-Only (incl. Raw 3D->4Str)", m_raw_e2e, s_raw_e2e),
                ("E2E Skel+ZSL  (incl. Raw 3D->4Str)", m_raw_e2ez, s_raw_e2ez),
            ])

        logger.info(
            f"\n--- Batch Size B = {bs} ({gpu_name}, BF16 | Peak VRAM: E2E={peak_e2e_mb:.1f} MB, E2E+ZSL={peak_e2ez_mb:.1f} MB) ---"
        )
        for label, mm, ss in rows:
            ms_clip = mm / bs
            std_clip = ss / bs
            hz = 1000.0 / max(1e-9, ms_clip)
            logger.info(
                f"  {label:38s} | {mm:8.3f} ± {ss:6.3f} ms/batch | {ms_clip:7.4f} ± {std_clip:6.4f} ms/clip | {hz:10.1f} Hz"
            )

        del raw_3d, kin, smask, enc_out, pooled, q_graph, q_flat, q_sem, z_sem
        torch.cuda.empty_cache()

    logger.info("\n" + "=" * 96)
    logger.info(" CONSUMER-GPU BENCHMARK COMPLETE")
    logger.info("=" * 96)


if __name__ == "__main__":
    main()
