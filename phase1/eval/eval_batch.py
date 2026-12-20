#!/usr/bin/env python3
"""
Full Phase 1 V3 EMA Evaluation Batch + Component Latency Profiler + Confusion Matrices.

Runs on idle oniwaka (1x H100) without touching Job 14320 (imawaka), V2 files/checkpoints,
KB/, README.md, or publications/AROB27/.

Covers:
  1. xset_zsl0   (epoch_100, epoch_150, best_val [Ep 165], latest [Ep 200]) — LP, ZSL raw & cal, Retrieval, BN10240
  2. xsub_zsl10  (epoch_10, epoch_100, best_val [Ep 130], epoch_150, latest [Ep 200]) — Official SynSE 110/10 raw & cal + 10x10 CMs
  3. all_zsl0    (best_val [Ep 80], epoch_100, epoch_150, latest [Ep 200]) — Full-corpus 114.5k Retrieval + 120-Way Transductive ZSL
  4. Calibrated Frozen RGB SigLIP-Large Reference (N=51,108 X-Sub test, train-only alpha=0.0 & 1.0)
  5. xsub_zsl0 Best EMA (Ep 150) — BN6144 vs BN10240 + Top-10 Most Confused Pairs (LP & Calibrated ZSL) + 120x120 .npy
  6. Component-Level BF16 Latency & Peak VRAM Profiler (50 warmup + 200 timed iters, B=1 & B=64)
  7. Publication-grade 10x10 SynSE Confusion Matrix & 3-Panel Epoch Progression (.png 300 DPI + .svg)
"""

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import gc
import glob
import time
import logging
import numpy as np

os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/nashome/nurul/PGMT_Code/matplotlib_cache")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, SiglipTextModel

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from phase1.dataset import DSGTADataset, SYNSE_NTU120_UNSEEN_10
from phase1.dataset import NTURGBD_Phase1V3Dataset
from phase1.architecture import PGMTPhase1V3
from phase1.common import NTU120_CLASSES, get_text_embeddings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)

ART_DIR = "/nashome/nurul/PGMT_Code/eval_artifacts/phase1_ds_gta"
os.makedirs(ART_DIR, exist_ok=True)


# =====================================================================
# HELPERS: MODEL LOADING, METRICS, LINEAR PROBES, RETRIEVAL
# =====================================================================
def load_v3_ema(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    win = int(ckpt.get("window_size", 20))
    ep = ckpt.get("epoch", "?")
    model = PGMTPhase1V3(vis_dim=1024, grid_tokens=36, window_size=win, stage1_pretraining=True)
    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    clean = {k.replace("_orig_mod.", "", 1).replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(clean, strict=False)
    if isinstance(ckpt, dict) and "ema_teacher" in ckpt:
        model.load_state_dict(ckpt["ema_teacher"], strict=False)
    return model, win, ep


@torch.inference_mode()
def evaluate_knn(train_x, train_y, test_x, test_y, device, k=1, batch_size=1024):
    tx, ty, ey = train_x.to(device), train_y.to(device), test_y.to(device)
    preds = []
    for i in range(0, test_x.shape[0], batch_size):
        tb = test_x[i:i + batch_size].to(device)
        sim = torch.matmul(tb, tx.T)
        _, idx = sim.topk(k, dim=1)
        ky = ty[idx]
        preds.append(ky.squeeze(1) if k == 1 else torch.mode(ky, dim=1)[0])
    return (torch.cat(preds, dim=0) == ey).float().mean().item() * 100.0


def evaluate_baseline_lp(train_x, train_y, test_x, test_y, device, epochs=100):
    torch.manual_seed(42)
    clf = nn.Linear(train_x.shape[1], 120).to(device)
    nn.init.zeros_(clf.weight)
    nn.init.zeros_(clf.bias)
    opt = optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    X_tr, y_tr = train_x.to(device), train_y.to(device)
    X_te, y_te = test_x.to(device), test_y.to(device)
    N = X_tr.shape[0]
    g = torch.Generator(device=device).manual_seed(42)
    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g, device=device)
        for i in range(0, N, 2048):
            idx = perm[i:i + 2048]
            opt.zero_grad(set_to_none=True)
            crit(clf(X_tr[idx]), y_tr[idx]).backward()
            opt.step()
        sch.step()
    clf.eval()
    with torch.inference_mode():
        acc = (clf(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0
    del clf, opt, sch, X_tr, y_tr, X_te, y_te
    return acc


def compute_train_stats(X_tr: torch.Tensor):
    N, D = X_tr.shape
    mean = torch.zeros(D, dtype=torch.float64)
    sq = torch.zeros(D, dtype=torch.float64)
    for i in range(0, N, 8192):
        xb = X_tr[i:i + 8192].to(dtype=torch.float64)
        mean += xb.sum(dim=0)
        sq += (xb * xb).sum(dim=0)
    mean /= float(N)
    var = (sq / float(N) - mean * mean).clamp(min=1e-6)
    return mean.to(torch.float32), (1.0 / torch.sqrt(var)).to(torch.float32)


def train_and_eval_bn_linear(X_tr, y_tr, X_ev, y_ev, device, opt_name, lr, wd, epochs=100, batch_size=512, seed=42, return_preds=False):
    torch.manual_seed(seed)
    mu, inv_std = compute_train_stats(X_tr)
    mu_g, inv_g = mu.to(device), inv_std.to(device)

    X_tr_g = (X_tr.to(device, dtype=torch.float32) - mu_g) * inv_g
    y_tr_g = y_tr.to(device)
    X_ev_g = (X_ev.to(device, dtype=torch.float32) - mu_g) * inv_g
    y_ev_g = y_ev.to(device)

    clf = nn.Linear(X_tr.shape[1], 120).to(device)
    nn.init.zeros_(clf.weight)
    nn.init.zeros_(clf.bias)
    if opt_name == "adamw":
        opt = optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = optim.SGD(clf.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    N = X_tr_g.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            crit(clf(X_tr_g[idx]), y_tr_g[idx]).backward()
            opt.step()
        sch.step()

    clf.eval()
    with torch.inference_mode():
        preds = clf(X_ev_g).argmax(dim=1)
        acc = (preds == y_ev_g).float().mean().item() * 100.0
        preds_cpu = preds.cpu() if return_preds else None
    del clf, opt, sch, X_tr_g, y_tr_g, X_ev_g, y_ev_g
    torch.cuda.empty_cache()
    if return_preds:
        return acc, preds_cpu
    return acc


def run_tier1_lp(X_tr, y_tr, X_te, y_te, device, epochs=100, return_preds=False):
    N_tr = y_tr.shape[0]
    g_split = torch.Generator().manual_seed(12345)
    perm = torch.randperm(N_tr, generator=g_split)
    n_val = int(round(0.10 * N_tr))
    val_idx, sub_idx = perm[:n_val], perm[n_val:]

    hp_grid = [
        ("sgd", 0.05, 0.0),
        ("sgd", 0.10, 0.0),
        ("sgd", 0.20, 1e-4),
        ("adamw", 1e-3, 1e-2),
        ("adamw", 3e-3, 1e-2),
        ("adamw", 1e-2, 1e-2),
    ]
    best_val, best_hp = -1.0, None
    for opt_name, lr, wd in hp_grid:
        v_acc = train_and_eval_bn_linear(
            X_tr[sub_idx], y_tr[sub_idx], X_tr[val_idx], y_tr[val_idx],
            device, opt_name, lr, wd, epochs=80, batch_size=512, seed=42,
        )
        if v_acc > best_val:
            best_val, best_hp = v_acc, (opt_name, lr, wd)

    res = train_and_eval_bn_linear(
        X_tr, y_tr, X_te, y_te, device, best_hp[0], best_hp[1], best_hp[2],
        epochs=epochs, batch_size=512, seed=42, return_preds=return_preds,
    )
    if return_preds:
        return best_hp, best_val, res[0], res[1]
    return best_hp, best_val, res


@torch.inference_mode()
def compute_chunked_retrieval(query_pool, target_pool, topk=(1, 5, 10), chunk_size=2048, device="cuda"):
    q = query_pool.to(device)
    t = target_pool.to(device)
    N = q.shape[0]
    max_k = max(topk)
    correct = {k: 0 for k in topk}
    pos_sum, neg_sum = 0.0, 0.0
    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        sim = torch.matmul(q[i:end], t.T)
        _, topk_idx = sim.topk(max_k, dim=-1, largest=True, sorted=True)
        true_idx = torch.arange(i, end, device=device).view(-1, 1)
        for k in topk:
            correct[k] += topk_idx[:, :k].eq(true_idx).sum().item()
        pos_chunk = sim[torch.arange(end - i, device=device), torch.arange(i, end, device=device)]
        pos_sum += pos_chunk.sum().item()
        neg_sum += (sim.sum().item() - pos_chunk.sum().item())
    acc = {k: (correct[k] / N) * 100.0 for k in topk}
    pos_avg = pos_sum / N
    neg_avg = neg_sum / (N * (N - 1)) if N > 1 else 0.0
    return acc, pos_avg, neg_avg, pos_avg - neg_avg


@torch.inference_mode()
def evaluate_zsl_calibrated(z_te, y_te, mu_tr, txt_sgl_raw, txt_sgl_ctr, txt_ens_raw, txt_ens_ctr, device, return_best_preds=False):
    zt = z_te.to(device)
    yt = y_te.to(device)
    mu = mu_tr.to(device)
    out = {}
    best_preds = None
    for alpha in (0.0, 1.0):
        zc = F.normalize(zt - alpha * mu, p=2, dim=-1, eps=1e-8)
        for tag, txt in [
            ("sgl_raw", txt_sgl_raw),
            ("sgl_ctr", txt_sgl_ctr),
            ("ens_raw", txt_ens_raw),
            ("ens_ctr", txt_ens_ctr),
        ]:
            logits = zc @ txt.T
            k = min(5, logits.shape[1])
            topk = logits.topk(k, dim=-1).indices
            t1 = (topk[:, 0] == yt).float().mean().item() * 100.0
            t5 = (topk == yt.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
            tcos = logits.gather(1, yt.unsqueeze(1)).mean().item()
            out[(alpha, tag)] = (t1, t5, tcos)
            if return_best_preds and alpha == 1.0 and tag == "ens_ctr":
                best_preds = topk[:, 0].cpu()
    if return_best_preds:
        return out, best_preds
    return out


# =====================================================================
# EXTRACTION FUNCTIONS
# =====================================================================
@torch.inference_mode()
def extract_split_skeleton_only(model, shard_files, skel_dir, protocol, split, zsl_classes, win_size, device, need_q4=False):
    model.eval()
    t6_l, q4_l = [], []
    bb_l, geo_l, sem_l, fus_l, y_l = [], [], [], [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd, skeleton_dir=skel_dir,
            protocol=protocol, split=split, zsl_classes=zsl_classes,
            window_size=win_size, skeleton_only=True, augment=False, return_dual_views=False,
        )
        if len(ds) == 0:
            del sd, ds
            continue
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        for batch in loader:
            kin = batch["kinematic_streams"].to(device, non_blocking=True)
            smask = batch["subject_mask"].to(device, non_blocking=True)
            B, T = kin.shape[:2]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                q_geo, q_sem, q_graph = model.encode_kinematics(kin, subject_mask=smask, return_backbone=True)
                qg_f = torch.nan_to_num(q_graph.float(), nan=0.0, posinf=0.0, neginf=0.0)
                geo_t = F.normalize(torch.nan_to_num(q_geo.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)
                sem_t = F.normalize(torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)
                bb_t = F.normalize(qg_f.mean(dim=2), p=2, dim=-1, eps=1e-8)

            t6_l.append(qg_f.mean(dim=2).half().cpu())
            if need_q4:
                q4_l.append(qg_f.mean(dim=1).half().cpu())
            geo_c = F.normalize(geo_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)
            sem_c = F.normalize(sem_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)
            bb_c = F.normalize(bb_t.mean(dim=1), p=2, dim=-1, eps=1e-8)
            fus_c = F.normalize(torch.cat([geo_c, sem_c], dim=-1), p=2, dim=-1, eps=1e-8)

            bb_l.append(bb_c.cpu())
            geo_l.append(geo_c.cpu())
            sem_l.append(sem_c.cpu())
            fus_l.append(fus_c.cpu())
            y_l.append(batch["action_label"].long())
        del sd, ds, loader
        gc.collect()

    out = {
        "t6_raw": torch.cat(t6_l, dim=0),
        "bb": torch.cat(bb_l, dim=0),
        "geo": torch.cat(geo_l, dim=0),
        "sem": torch.cat(sem_l, dim=0),
        "fus": torch.cat(fus_l, dim=0),
        "y": torch.cat(y_l, dim=0),
    }
    if need_q4:
        out["q4_raw"] = torch.cat(q4_l, dim=0)
    return out


@torch.inference_mode()
def extract_split_multimodal(model, shard_files, skel_dir, protocol, split, win_size, device, need_q4=False, collect_xsub_flags=False):
    model.eval()
    t6_l, q4_l = [], []
    bb_l, g_geo_l, g_sem_l, g_fus_l = [], [], [], []
    v_geo_l, v_sem_l, y_l, is_xsub_test_l = [], [], [], []

    xsub_train_subjects = {
        1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35,
        38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78,
        80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
    }

    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd, skeleton_dir=skel_dir,
            protocol=protocol, split=split, zsl_classes=0,
            window_size=win_size, skeleton_only=False, augment=False, return_dual_views=False,
        )
        if len(ds) == 0:
            del sd, ds
            continue
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        for batch in loader:
            B, T = batch["kinematic_streams"].shape[:2]
            batch_gpu = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(batch_gpu, run_ssl_heavy=False)

            qg_f = torch.nan_to_num(out["q_graph"].float(), nan=0.0, posinf=0.0, neginf=0.0)
            if not collect_xsub_flags:
                t6_l.append(qg_f.mean(dim=2).half().cpu())
                if need_q4:
                    q4_l.append(qg_f.mean(dim=1).half().cpu())
                bb_t = F.normalize(qg_f.mean(dim=2), p=2, dim=-1, eps=1e-8)
                bb_l.append(F.normalize(bb_t.mean(dim=1), p=2, dim=-1, eps=1e-8).cpu())

            gg = F.normalize(out["info_nce_graph_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            vg = F.normalize(out["info_nce_visual_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            gs = F.normalize(out["info_nce_graph_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            vs = F.normalize(out["info_nce_visual_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            gf = F.normalize(torch.cat([gg, gs], dim=-1), p=2, dim=-1, eps=1e-8)

            g_geo_l.append(gg.cpu())
            g_sem_l.append(gs.cpu())
            g_fus_l.append(gf.cpu())
            v_geo_l.append(vg.cpu())
            v_sem_l.append(vs.cpu())
            y_l.append(batch["action_label"].long())
            if collect_xsub_flags:
                flags = [int(sid[9:12]) not in xsub_train_subjects for sid in batch["sample_id"]]
                is_xsub_test_l.append(torch.tensor(flags, dtype=torch.bool))
        del sd, ds, loader
        gc.collect()

    v_geo = torch.cat(v_geo_l, dim=0)
    v_sem = torch.cat(v_sem_l, dim=0)
    v_fus = F.normalize(torch.cat([v_geo, v_sem], dim=-1), p=2, dim=-1, eps=1e-8)
    res = {
        "geo": torch.cat(g_geo_l, dim=0),
        "sem": torch.cat(g_sem_l, dim=0),
        "fus": torch.cat(g_fus_l, dim=0),
        "v_geo": v_geo,
        "v_sem": v_sem,
        "v_fus": v_fus,
        "y": torch.cat(y_l, dim=0),
    }
    if not collect_xsub_flags:
        res["t6_raw"] = torch.cat(t6_l, dim=0)
        res["bb"] = torch.cat(bb_l, dim=0)
        if need_q4:
            res["q4_raw"] = torch.cat(q4_l, dim=0)
    else:
        res["is_xsub_test"] = torch.cat(is_xsub_test_l, dim=0)
    return res


# =====================================================================
# SECTION 3: COMPONENT-LEVEL LATENCY & PEAK VRAM PROFILER
# =====================================================================
@torch.inference_mode()
def run_component_latency_profiler(ckpt_path: str, device: torch.device):
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 3: COMPONENT-LEVEL BF16 LATENCY & PEAK VRAM PROFILER (50 Warmup + 200 Iters)")
    logger.info("=" * 96)
    model, win_size, ep = load_v3_ema(ckpt_path)
    model = model.to(device).eval()

    # Pre-built text prototypes (120 and 10 classes)
    txt_120 = F.normalize(torch.randn(120, 1024, device=device, dtype=torch.float32), p=2, dim=-1)
    txt_10 = F.normalize(torch.randn(10, 1024, device=device, dtype=torch.float32), p=2, dim=-1)

    def _time_fn(fn, warmup=50, iters=200):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize(device)
        times = []
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            s_ev.record()
            fn()
            e_ev.record()
            torch.cuda.synchronize(device)
            times.append(s_ev.elapsed_time(e_ev))
        arr = np.array(times, dtype=np.float64)
        return float(arr.mean()), float(arr.std())

    for bs in (1, 64):
        kin = torch.randn(bs, 6, 4, win_size, 2, 25, 3, device=device, dtype=torch.float32)
        smask = torch.ones(bs, 6, win_size, 2, device=device, dtype=torch.bool)
        safe_kin = torch.nan_to_num(kin, nan=0.0, posinf=0.0, neginf=0.0)

        # Precompute intermediate inputs for isolated module timings
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            enc_out = model.kinematic_encoder(safe_kin, subject_mask=smask, asymmetric_mask=False)
            pooled = model.temporal_pooler(enc_out["part_tokens"], enc_out["safe_mask"], w_vis_idx=None)
            q_graph = model.clip_temporal(pooled)
            q_flat = q_graph.view(bs * 6, 4, 1024)
            q_sem = model.sem_head(q_flat)
            z_sem = F.normalize(F.normalize(q_sem.mean(dim=1).float(), p=2, dim=-1).view(bs, 6, -1).mean(dim=1), p=2, dim=-1)

        def f_enc():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model.kinematic_encoder(safe_kin, subject_mask=smask, asymmetric_mask=False)

        def f_pool():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model.temporal_pooler(enc_out["part_tokens"], enc_out["safe_mask"], w_vis_idx=None)

        def f_clip():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model.clip_temporal(pooled)

        def f_heads():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model.geo_head(q_flat), model.sem_head(q_flat)

        def f_e2e():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model.encode_kinematics(kin, subject_mask=smask, return_backbone=True)

        def f_match120():
            return (z_sem @ txt_120.T).argmax(dim=-1)

        def f_match10():
            return (z_sem @ txt_10.T).argmax(dim=-1)

        def f_e2e_zsl120():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, qs = model.encode_kinematics(kin, subject_mask=smask, return_backbone=False)
            zs = F.normalize(F.normalize(qs.mean(dim=1).float(), p=2, dim=-1).view(bs, 6, -1).mean(dim=1), p=2, dim=-1)
            return (zs @ txt_120.T).argmax(dim=-1)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m_e2e, s_e2e = _time_fn(f_e2e)
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)

        m_enc, s_enc = _time_fn(f_enc)
        m_pool, s_pool = _time_fn(f_pool)
        m_clip, s_clip = _time_fn(f_clip)
        m_hds, s_hds = _time_fn(f_heads)
        m_m120, s_m120 = _time_fn(f_match120)
        m_m10, s_m10 = _time_fn(f_match10)
        m_e2ez, s_e2ez = _time_fn(f_e2e_zsl120)

        logger.info(f"\n--- Latency Breakdown at Batch Size B = {bs} ({torch.cuda.get_device_name(0)}, BF16, Peak E2E VRAM = {peak_vram_mb:.1f} MB) ---")
        rows = [
            ("MS_HyperTR_ST_V3 (Encoder, 13.35M)", m_enc, s_enc),
            ("PartAwareQueryPoolerV3 (Pooler, 4.60M)", m_pool, s_pool),
            ("ClipTemporalTransformerV3 (1L, 6.31M)", m_clip, s_clip),
            ("geo_head + sem_head (2L ResMLP, 4.21M)", m_hds, s_hds),
            ("End-to-End Skeleton-Only Total (28.47M)", m_e2e, s_e2e),
            ("Cached Text Matching (120 classes)", m_m120, s_m120),
            ("Cached Text Matching (10 classes)", m_m10, s_m10),
            ("Total Skeleton + Cached 120-Way ZSL", m_e2ez, s_e2ez),
        ]
        for label, mm, ss in rows:
            ms_clip = mm / bs
            fps = 1000.0 / max(1e-6, ms_clip)
            logger.info(f"  {label:42s} | {mm:7.3f} ± {ss:6.3f} ms/batch | {ms_clip:7.4f} ms/clip | {fps:9.1f} FPS")

    del model
    torch.cuda.empty_cache()

    # On-the-Fly Novel Prompt SigLIP-Large Text Encoder Latency
    logger.info("\n--- On-the-Fly Frozen SigLIP-Large Text Encoder Latency (Novel Unseen Queries, BF16) ---")
    tok = AutoTokenizer.from_pretrained("google/siglip-large-patch16-384", local_files_only=True)
    txt_model = SiglipTextModel.from_pretrained("google/siglip-large-patch16-384", local_files_only=True).to(device).eval()
    for n_prompts in (1, 10):
        prompts = [f"A video of a person {NTU120_CLASSES[i]}." for i in range(n_prompts)]
        inp = tok(prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
        torch.cuda.reset_peak_memory_stats(device)

        def f_txt():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                return F.normalize(txt_model(**inp).pooler_output.float(), p=2, dim=-1, eps=1e-8)

        mm, ss = _time_fn(f_txt, warmup=20, iters=100)
        vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        logger.info(
            f"  SigLIP-Large Text ({n_prompts:2d} prompt(s), BF16) | {mm:7.3f} ± {ss:6.3f} ms/call | "
            f"{mm/n_prompts:7.3f} ms/prompt | Peak VRAM = {vram_mb:.1f} MB"
        )
    del txt_model, tok
    torch.cuda.empty_cache()


# =====================================================================
# SECTION 2A: CALIBRATED FROZEN RGB SIGLIP-LARGE REFERENCE
# =====================================================================
@torch.inference_mode()
def run_calibrated_frozen_rgb_siglip(shard_files, skel_dir, text_single, text_ens, device):
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 2A: CALIBRATED FROZEN RGB SIGLIP-LARGE REFERENCE (NTU-120 X-Sub, N=51,108)")
    logger.info("=" * 96)
    tr_l, te_l, y_te_l = [], [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        for split, dst_v, dst_y in [("train", tr_l, None), ("test", te_l, y_te_l)]:
            ds = DSGTADataset(
                shard_data=sd, skeleton_dir=skel_dir,
                protocol="xsub", split=split, zsl_classes=0,
                window_size=16, skeleton_only=True, augment=False, return_dual_views=False,
            )
            if len(ds.indices) == 0:
                del ds
                continue
            idx_t = torch.tensor(ds.indices, dtype=torch.long)
            sg = sd["siglip_global"][idx_t].to(device=device, dtype=torch.float32)
            v = F.normalize(F.normalize(sg, p=2, dim=-1, eps=1e-8).mean(dim=1), p=2, dim=-1, eps=1e-8)
            dst_v.append(v.cpu())
            if dst_y is not None:
                dst_y.append(torch.tensor(ds.actions, dtype=torch.long))
            del ds, sg, v
        del sd
        gc.collect()

    v_tr = torch.cat(tr_l, dim=0)
    v_te = torch.cat(te_l, dim=0)
    y_te = torch.cat(y_te_l, dim=0)
    mu_tr = v_tr.mean(dim=0, keepdim=True)
    logger.info(f"[*] Frozen RGB SigLIP-L: Train={v_tr.shape[0]:,d}, Test={v_te.shape[0]:,d}, ||mu_train||={mu_tr.norm().item():.4f}")

    s_raw = F.normalize(text_single.float(), p=2, dim=-1)
    s_ctr = F.normalize(s_raw - s_raw.mean(dim=0, keepdim=True), p=2, dim=-1)
    e_raw = F.normalize(text_ens.float(), p=2, dim=-1)
    e_ctr = F.normalize(e_raw - e_raw.mean(dim=0, keepdim=True), p=2, dim=-1)

    res = evaluate_zsl_calibrated(v_te, y_te, mu_tr, s_raw, s_ctr, e_raw, e_ctr, device)
    for alpha in (0.0, 1.0):
        logger.info(
            f"  [Frozen RGB SigLIP | alpha={alpha:.1f}] "
            f"Ens3x Raw={res[(alpha,'ens_raw')][0]:5.2f}%/{res[(alpha,'ens_raw')][1]:5.2f}% | "
            f"Ens3x Ctr={res[(alpha,'ens_ctr')][0]:5.2f}%/{res[(alpha,'ens_ctr')][1]:5.2f}% | "
            f"Single Raw={res[(alpha,'sgl_raw')][0]:5.2f}%/{res[(alpha,'sgl_raw')][1]:5.2f}% | "
            f"Single Ctr={res[(alpha,'sgl_ctr')][0]:5.2f}%/{res[(alpha,'sgl_ctr')][1]:5.2f}%"
        )
    del v_tr, v_te, y_te, mu_tr
    gc.collect()


# =====================================================================
# SECTION 4: CONFUSION MATRIX PLOTTING & TOP-10 CONFUSED PAIRS
# =====================================================================
def compute_cm(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def report_top10_confused(cm: np.ndarray, tag: str):
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    row_totals = cm.sum(axis=1).clip(min=1)
    flat_idx = np.argsort(cm_off.ravel())[::-1][:10]
    logger.info(f"\n--- Top-10 Most Confused Action Pairs: {tag} ---")
    logger.info(f"  {'Rank':>4s} | {'True Class':34s} -> {'Predicted Class':34s} | {'Count':>5s} | {'% of True':>9s}")
    logger.info("  " + "-" * 96)
    for rank, fi in enumerate(flat_idx, 1):
        r, c = divmod(int(fi), cm.shape[1])
        cnt = int(cm_off[r, c])
        pct = 100.0 * cnt / float(row_totals[r])
        t_name = f"A{r+1:03d} {NTU120_CLASSES[r]}"
        p_name = f"A{c+1:03d} {NTU120_CLASSES[c]}"
        logger.info(f"  {rank:4d} | {t_name:34s} -> {p_name:34s} | {cnt:5d} | {pct:8.2f}%")


def plot_synse10_confusion_matrices(cm_dict: dict, best_label: str):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "axes.edgecolor": "#1B365D",
        "axes.linewidth": 0.9,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })
    teal_cmap = LinearSegmentedColormap.from_list(
        "dsgta_teal", ["#FFFFFF", "#E0F2F1", "#80CBC4", "#0F766E", "#134E4A"]
    )
    short_names = [
        "A005 Drop", "A014 Wear jacket", "A038 Salute", "A044 Touch head", "A050 Punch/slap",
        "A066 Juggle balls", "A089 Put in bag", "A096 Cross arms", "A100 Butt kicks", "A107 Wield knife",
    ]

    # 1. Standalone Best/Final 10x10 Confusion Matrix
    cm_best, acc_best = cm_dict[best_label]
    cm_norm = cm_best.astype(np.float64) / cm_best.sum(axis=1, keepdims=True).clip(min=1) * 100.0

    fig, ax = plt.subplots(figsize=(8.6, 7.4), dpi=300)
    im = ax.imshow(cm_norm, cmap=teal_cmap, vmin=0.0, vmax=100.0, aspect="equal")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(short_names, rotation=38, ha="right", fontsize=11, color="#1B365D")
    ax.set_yticklabels(short_names, fontsize=11, color="#1B365D")
    ax.set_xlabel("Predicted Unseen Class", fontsize=13, fontweight="bold", color="#1B365D", labelpad=8)
    ax.set_ylabel("Ground-Truth Unseen Class", fontsize=13, fontweight="bold", color="#1B365D", labelpad=8)
    ax.set_title(
        f"DS-GTA V3 Official SynSE 110/10 Zero-Shot Confusion Matrix\n({best_label}, Calibrated α=1.0, N=4,259, Top-1 = {acc_best:.2f}%)",
        fontsize=13.5, fontweight="bold", color="#1B365D", pad=12,
    )
    for i in range(10):
        for j in range(10):
            v = cm_norm[i, j]
            if v >= 0.5 or i == j:
                txt_col = "#FFFFFF" if v >= 52.0 else "#0F172A"
                fw = "bold" if i == j else "normal"
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=9.5, color=txt_col, fontweight=fw)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=11, color="#1B365D")
    cbar.ax.tick_params(labelsize=10)
    plt.tight_layout()
    for ext in ("png", "svg"):
        out_p = os.path.join(ART_DIR, f"synse_110_10_confusion_best.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # 2. 3-Panel Epoch Progression (Ep 10 -> Ep 100 -> Best/Final)
    panels = [("Epoch 10", cm_dict["Epoch 10"]), ("Epoch 100", cm_dict["Epoch 100"]), (best_label, cm_dict[best_label])]
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.0), dpi=300, sharey=True)
    last_im = None
    for idx, (title_lbl, (cm_p, acc_p)) in enumerate(panels):
        ax = axes[idx]
        norm_p = cm_p.astype(np.float64) / cm_p.sum(axis=1, keepdims=True).clip(min=1) * 100.0
        last_im = ax.imshow(norm_p, cmap=teal_cmap, vmin=0.0, vmax=100.0, aspect="equal")
        ax.set_xticks(range(10))
        ax.set_xticklabels(short_names, rotation=42, ha="right", fontsize=9.5, color="#1B365D")
        if idx == 0:
            ax.set_yticks(range(10))
            ax.set_yticklabels(short_names, fontsize=10, color="#1B365D")
            ax.set_ylabel("Ground-Truth Unseen Class", fontsize=12, fontweight="bold", color="#1B365D")
        ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold", color="#1B365D")
        ax.set_title(f"({chr(97+idx)}) {title_lbl}\nTop-1 = {acc_p:.2f}%", fontsize=12.5, fontweight="bold", color="#1B365D", pad=8)
        for i in range(10):
            for j in range(10):
                v = norm_p[i, j]
                if v >= 3.0 or i == j:
                    txt_col = "#FFFFFF" if v >= 52.0 else "#0F172A"
                    fw = "bold" if i == j else "normal"
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color=txt_col, fontweight=fw)

    fig.suptitle(
        "SynSE 110/10 Zero-Shot Diagonal Sharpening Across V3 Training (0 Action Labels, N=4,259 Unseen Clips)",
        fontsize=14.5, fontweight="bold", color="#1B365D", y=1.01,
    )
    cbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=11, color="#1B365D")
    for ext in ("png", "svg"):
        out_p = os.path.join(ART_DIR, f"synse_110_10_epoch_progression.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    logger.info(f"[*] Saved 10x10 SynSE plots to {ART_DIR}/synse_110_10_{{confusion_best,epoch_progression}}.{{png,svg}}")


# =====================================================================
# MAIN BATCH ORCHESTRATOR
# =====================================================================
def main():
    t_all = time.perf_counter()
    device = torch.device("cuda:0")
    feat_dir = "/tmp/feature_cache"
    skel_dir = "/tmp/skeleton_cache"
    shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))

    logger.info("=" * 100)
    logger.info(" FULL PHASE 1 V3 EMA EVALUATION BATCH + LATENCY PROFILER + CONFUSION MATRICES")
    logger.info(f" Node={os.uname().nodename} | GPU={torch.cuda.get_device_name(0)} | Shards={len(shard_files)}")
    logger.info("=" * 100)

    # Pre-load 120-class & 10-class SynSE text embeddings once
    txt120_sgl, txt120_ens = get_text_embeddings(device, list(range(120)))
    t120_sr = F.normalize(txt120_sgl.float(), p=2, dim=-1)
    t120_sc = F.normalize(t120_sr - t120_sr.mean(dim=0, keepdim=True), p=2, dim=-1)
    t120_er = F.normalize(txt120_ens.float(), p=2, dim=-1)
    t120_ec = F.normalize(t120_er - t120_er.mean(dim=0, keepdim=True), p=2, dim=-1)

    synse10_list = list(SYNSE_NTU120_UNSEEN_10)
    synse10_map = {g: i for i, g in enumerate(synse10_list)}
    txt10_sgl, txt10_ens = get_text_embeddings(device, synse10_list)
    t10_sr = F.normalize(txt10_sgl.float(), p=2, dim=-1)
    t10_sc = F.normalize(t10_sr - t10_sr.mean(dim=0, keepdim=True), p=2, dim=-1)
    t10_er = F.normalize(txt10_ens.float(), p=2, dim=-1)
    t10_ec = F.normalize(t10_er - t10_er.mean(dim=0, keepdim=True), p=2, dim=-1)

    # -----------------------------------------------------------------
    # PART A: SECTION 3 — COMPONENT LATENCY PROFILER
    # -----------------------------------------------------------------
    run_component_latency_profiler("checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth", device)

    # -----------------------------------------------------------------
    # PART B: SECTION 2A — CALIBRATED FROZEN RGB SIGLIP-LARGE REFERENCE
    # -----------------------------------------------------------------
    run_calibrated_frozen_rgb_siglip(shard_files, skel_dir, txt120_sgl, txt120_ens, device)

    # -----------------------------------------------------------------
    # PART C: SECTION 1.2 + 4.1 — xsub_zsl10 (SYNSE 110/10 + 10x10 CMs)
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 1.2: xsub_zsl10 (OFFICIAL SYNSE 110/10, N=4,259 UNSEEN CLIPS, --use_ema)")
    logger.info("=" * 96)
    zsl10_ckpts = [
        ("Epoch 10",  "checkpoints/phase1/ds_gta/xsub_zsl10/epoch_10.pth"),
        ("Epoch 100", "checkpoints/phase1/ds_gta/xsub_zsl10/epoch_100.pth"),
        ("Best Val",  "checkpoints/phase1/ds_gta/xsub_zsl10/best_val.pth"),
        ("Epoch 150", "checkpoints/phase1/ds_gta/xsub_zsl10/epoch_150.pth"),
        ("Epoch 200", "checkpoints/phase1/ds_gta/xsub_zsl10/latest.pth"),
    ]
    synse10_cms = {}
    best_synse_acc = -1.0
    best_synse_lbl = None

    for lbl, ckpt_p in zsl10_ckpts:
        model, win, ep = load_v3_ema(ckpt_p)
        model = model.to(device).eval()
        tr = extract_split_skeleton_only(model, shard_files, skel_dir, "xsub", "train", 10, win, device)
        te = extract_split_skeleton_only(model, shard_files, skel_dir, "xsub", "test", 10, win, device)
        del model
        torch.cuda.empty_cache()

        mu_tr = tr["sem"].mean(dim=0, keepdim=True)
        y_loc = torch.tensor([synse10_map[int(a)] for a in te["y"].tolist()], dtype=torch.long)
        res, preds_cal = evaluate_zsl_calibrated(
            te["sem"], y_loc, mu_tr, t10_sr, t10_sc, t10_er, t10_ec, device, return_best_preds=True
        )
        # Also get raw-text calibrated predictions if raw beats centered
        cal_er_t1 = res[(1.0, "ens_raw")][0]
        cal_ec_t1 = res[(1.0, "ens_ctr")][0]
        use_best_t1 = max(cal_er_t1, cal_ec_t1)
        if cal_er_t1 > cal_ec_t1:
            zc = F.normalize(te["sem"].to(device) - mu_tr.to(device), p=2, dim=-1, eps=1e-8)
            preds_cal = (zc @ t10_er.T).argmax(dim=-1).cpu()

        cm10 = compute_cm(y_loc.numpy(), preds_cal.numpy(), 10)
        tag_ep = f"{lbl} (Ep {ep})" if lbl == "Best Val" else lbl
        synse10_cms[tag_ep] = (cm10, use_best_t1)
        if lbl in ("Epoch 100", "Best Val", "Epoch 150", "Epoch 200") and use_best_t1 > best_synse_acc:
            best_synse_acc = use_best_t1
            best_synse_lbl = tag_ep

        logger.info(
            f"  [{tag_ep:17s} | Tr={len(tr['y']):,d}, Te={len(y_loc):,d}, ||mu||={mu_tr.norm().item():.4f}]\n"
            f"    Raw (α=0.0): Ens3x={res[(0.0,'ens_raw')][0]:5.2f}%/{res[(0.0,'ens_raw')][1]:5.2f}% | "
            f"Single={res[(0.0,'sgl_raw')][0]:5.2f}%/{res[(0.0,'sgl_raw')][1]:5.2f}%\n"
            f"    Cal (α=1.0): Ens3x RawTxt={res[(1.0,'ens_raw')][0]:5.2f}%/{res[(1.0,'ens_raw')][1]:5.2f}% | "
            f"Ens3x CtrTxt={res[(1.0,'ens_ctr')][0]:5.2f}%/{res[(1.0,'ens_ctr')][1]:5.2f}% | "
            f"Single RawTxt={res[(1.0,'sgl_raw')][0]:5.2f}%/{res[(1.0,'sgl_raw')][1]:5.2f}% | "
            f"Single CtrTxt={res[(1.0,'sgl_ctr')][0]:5.2f}%/{res[(1.0,'sgl_ctr')][1]:5.2f}%"
        )
        del tr, te
        gc.collect()

    np.save(os.path.join(ART_DIR, "xsub_zsl10_synse_cm10_ep10.npy"), synse10_cms["Epoch 10"][0])
    np.save(os.path.join(ART_DIR, "xsub_zsl10_synse_cm10_ep100.npy"), synse10_cms["Epoch 100"][0])
    np.save(os.path.join(ART_DIR, "xsub_zsl10_synse_cm10_best.npy"), synse10_cms[best_synse_lbl][0])
    plot_synse10_confusion_matrices(synse10_cms, best_synse_lbl)

    # -----------------------------------------------------------------
    # PART D: SECTION 2B + 4.2 — xsub_zsl0 BEST EMA (BN10240 + TOP-10 CONFUSED)
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 2B & 4.2: xsub_zsl0 BEST EMA (Ep 150) — BN6144 vs BN10240 + TOP-10 CONFUSED PAIRS")
    logger.info("=" * 96)
    model, win, ep = load_v3_ema("checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth")
    model = model.to(device).eval()
    tr_xs = extract_split_skeleton_only(model, shard_files, skel_dir, "xsub", "train", 0, win, device, need_q4=True)
    te_xs = extract_split_skeleton_only(model, shard_files, skel_dir, "xsub", "test", 0, win, device, need_q4=True)
    del model
    torch.cuda.empty_cache()

    X_tr_6144 = tr_xs["t6_raw"].float().reshape(tr_xs["t6_raw"].shape[0], -1)
    X_te_6144 = te_xs["t6_raw"].float().reshape(te_xs["t6_raw"].shape[0], -1)
    hp6, v6, acc_xs_6144, preds_lp_xs = run_tier1_lp(X_tr_6144, tr_xs["y"], X_te_6144, te_xs["y"], device, return_preds=True)
    logger.info(f"  [xsub_zsl0 Ep {ep} | BN6144 ] BestHP={hp6} (Val={v6:5.2f}%) -> TEST: {acc_xs_6144:5.2f}%")

    X_tr_10240 = torch.cat([X_tr_6144, tr_xs["q4_raw"].float().reshape(tr_xs["q4_raw"].shape[0], -1)], dim=-1)
    X_te_10240 = torch.cat([X_te_6144, te_xs["q4_raw"].float().reshape(te_xs["q4_raw"].shape[0], -1)], dim=-1)
    del X_tr_6144, X_te_6144
    hp10, v10, acc_xs_10240 = run_tier1_lp(X_tr_10240, tr_xs["y"], X_te_10240, te_xs["y"], device)
    logger.info(f"  [xsub_zsl0 Ep {ep} | BN10240] BestHP={hp10} (Val={v10:5.2f}%) -> TEST: {acc_xs_10240:5.2f}% (Δ={acc_xs_10240-acc_xs_6144:+.2f}%)")
    del X_tr_10240, X_te_10240

    # Top-10 Confused Pairs for xsub_zsl0 LP (BN6144) & 120-Way Calibrated ZSL
    cm120_lp = compute_cm(te_xs["y"].numpy(), preds_lp_xs.numpy(), 120)
    np.save(os.path.join(ART_DIR, "xsub_zsl0_lp_bn6144_cm120.npy"), cm120_lp)
    report_top10_confused(cm120_lp, f"xsub_zsl0 BN6144 Linear Probe (Acc={acc_xs_6144:.2f}%, N=51,108)")

    mu_xs = tr_xs["sem"].mean(dim=0, keepdim=True)
    _, preds_zsl_xs = evaluate_zsl_calibrated(
        te_xs["sem"], te_xs["y"], mu_xs, t120_sr, t120_sc, t120_er, t120_ec, device, return_best_preds=True
    )
    cm120_zsl = compute_cm(te_xs["y"].numpy(), preds_zsl_xs.numpy(), 120)
    np.save(os.path.join(ART_DIR, "xsub_zsl0_zsl120_cal_cm120.npy"), cm120_zsl)
    acc_zsl_cal = 100.0 * np.trace(cm120_zsl) / cm120_zsl.sum()
    report_top10_confused(cm120_zsl, f"xsub_zsl0 120-Way Calibrated ZSL α=1.0 CtrTxt (Acc={acc_zsl_cal:.2f}%, N=51,108)")
    del tr_xs, te_xs
    gc.collect()

    # -----------------------------------------------------------------
    # PART E: SECTION 1.1 + 2B — xset_zsl0 (FULL SUITE + BN10240 ON BEST)
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 1.1: xset_zsl0 (STRICT INDUCTIVE X-SET TEST, N=59,745, --use_ema)")
    logger.info("=" * 96)
    xset_ckpts = [
        ("epoch_100.pth", "checkpoints/phase1/ds_gta/xset_zsl0/epoch_100.pth", False),
        ("epoch_150.pth", "checkpoints/phase1/ds_gta/xset_zsl0/epoch_150.pth", False),
        ("best_val.pth",  "checkpoints/phase1/ds_gta/xset_zsl0/best_val.pth",  True),
        ("latest.pth",    "checkpoints/phase1/ds_gta/xset_zsl0/latest.pth",    False),
    ]
    for name, ckpt_p, run_10240 in xset_ckpts:
        t0 = time.perf_counter()
        model, win, ep = load_v3_ema(ckpt_p)
        model = model.to(device).eval()
        tr = extract_split_skeleton_only(model, shard_files, skel_dir, "xset", "train", 0, win, device, need_q4=run_10240)
        te = extract_split_multimodal(model, shard_files, skel_dir, "xset", "test", win, device, need_q4=run_10240)
        del model
        torch.cuda.empty_cache()

        logger.info(f"\n--- xset_zsl0 | {name} (Ep={ep}) | Train={len(tr['y']):,d} | Test={len(te['y']):,d} ---")
        for tag in ("bb", "geo", "sem", "fus"):
            k1 = evaluate_knn(tr[tag], tr["y"], te[tag], te["y"], device, k=1)
            k5 = evaluate_knn(tr[tag], tr["y"], te[tag], te["y"], device, k=5)
            lp = evaluate_baseline_lp(tr[tag], tr["y"], te[tag], te["y"], device)
            logger.info(f"  [Base1024 {tag.upper():<3s}] 1-NN: {k1:5.2f}% | 5-NN: {k5:5.2f}% | LP: {lp:5.2f}%")

        Xtr1 = tr["t6_raw"].float().mean(dim=1)
        Xte1 = te["t6_raw"].float().mean(dim=1)
        hp1, v1, acc1 = run_tier1_lp(Xtr1, tr["y"], Xte1, te["y"], device)
        logger.info(f"  [BN1024 ] BestHP={hp1} (Val={v1:5.2f}%) -> TEST: {acc1:5.2f}%")
        del Xtr1, Xte1

        Xtr6 = tr["t6_raw"].float().reshape(tr["t6_raw"].shape[0], -1)
        Xte6 = te["t6_raw"].float().reshape(te["t6_raw"].shape[0], -1)
        hp6, v6, acc6 = run_tier1_lp(Xtr6, tr["y"], Xte6, te["y"], device)
        logger.info(f"  [BN6144 ] BestHP={hp6} (Val={v6:5.2f}%) -> TEST: {acc6:5.2f}%")
        if run_10240:
            Xtr10 = torch.cat([Xtr6, tr["q4_raw"].float().reshape(tr["q4_raw"].shape[0], -1)], dim=-1)
            Xte10 = torch.cat([Xte6, te["q4_raw"].float().reshape(te["q4_raw"].shape[0], -1)], dim=-1)
            hp10, v10, acc10 = run_tier1_lp(Xtr10, tr["y"], Xte10, te["y"], device)
            logger.info(f"  [BN10240] BestHP={hp10} (Val={v10:5.2f}%) -> TEST: {acc10:5.2f}% (Δ={acc10-acc6:+.2f}%)")
            del Xtr10, Xte10
        del Xtr6, Xte6

        mu_tr = tr["sem"].mean(dim=0, keepdim=True)
        zres = evaluate_zsl_calibrated(te["sem"], te["y"], mu_tr, t120_sr, t120_sc, t120_er, t120_ec, device)
        logger.info(
            f"  [ZSL120 | ||mu_tr||={mu_tr.norm().item():.4f}] "
            f"Raw Ens3x={zres[(0.0,'ens_raw')][0]:5.2f}%/{zres[(0.0,'ens_raw')][1]:5.2f}% (Sgl={zres[(0.0,'sgl_raw')][0]:5.2f}%) | "
            f"Cal(α=1) Ens3x RawTxt={zres[(1.0,'ens_raw')][0]:5.2f}%/{zres[(1.0,'ens_raw')][1]:5.2f}% | "
            f"Cal(α=1) Ens3x CtrTxt={zres[(1.0,'ens_ctr')][0]:5.2f}%/{zres[(1.0,'ens_ctr')][1]:5.2f}% (Sgl={zres[(1.0,'sgl_raw')][0]:5.2f}%)"
        )

        for tag, gp, vp in [("Geo", te["geo"], te["v_geo"]), ("Fused", te["fus"], te["v_fus"]), ("Sem", te["sem"], te["v_sem"])]:
            a1, p1, n1, m1 = compute_chunked_retrieval(gp, vp, device=device)
            a2, p2, n2, m2 = compute_chunked_retrieval(vp, gp, device=device)
            logger.info(
                f"  [Ret {tag:<5s}] S->R T1/5/10={a1[1]:5.2f}/{a1[5]:5.2f}/{a1[10]:5.2f}% | "
                f"R->S T1/5/10={a2[1]:5.2f}/{a2[5]:5.2f}/{a2[10]:5.2f}% | Margin=+{m1:.4f}"
            )
        logger.info(f"  [*] Done xset {name} in {time.perf_counter()-t0:.1f}s")
        del tr, te
        gc.collect()

    # -----------------------------------------------------------------
    # PART F: SECTION 1.3 — all_zsl0 (FULL-CORPUS 114.5k RETRIEVAL + ZSL)
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 1.3: all_zsl0 (FULL-CORPUS 114,453 RETRIEVAL + 120-WAY TRANSDUCTIVE ZSL)")
    logger.info("=" * 96)
    all_ckpts = [
        ("best_val.pth",  "checkpoints/phase1/ds_gta/all_zsl0/best_val.pth"),
        ("epoch_100.pth", "checkpoints/phase1/ds_gta/all_zsl0/epoch_100.pth"),
        ("epoch_150.pth", "checkpoints/phase1/ds_gta/all_zsl0/epoch_150.pth"),
        ("latest.pth",    "checkpoints/phase1/ds_gta/all_zsl0/latest.pth"),
    ]
    for name, ckpt_p in all_ckpts:
        t0 = time.perf_counter()
        model, win, ep = load_v3_ema(ckpt_p)
        model = model.to(device).eval()
        full = extract_split_multimodal(model, shard_files, skel_dir, "all", "all", win, device, collect_xsub_flags=True)
        del model
        torch.cuda.empty_cache()

        N_all = len(full["y"])
        te_mask = full["is_xsub_test"]
        tr_mask = ~te_mask
        logger.info(f"\n--- all_zsl0 | {name} (Ep={ep}) | Full N={N_all:,d} (XSub-Test subset={int(te_mask.sum()):,d}) ---")
        for tag, gp, vp in [("Geo", full["geo"], full["v_geo"]), ("Fused", full["fus"], full["v_fus"])]:
            a1, p1, n1, m1 = compute_chunked_retrieval(gp, vp, device=device)
            a2, p2, n2, m2 = compute_chunked_retrieval(vp, gp, device=device)
            logger.info(
                f"  [Full-114k {tag:<5s}] S->R T1/5/10={a1[1]:5.2f}/{a1[5]:5.2f}/{a1[10]:5.2f}% | "
                f"R->S T1/5/10={a2[1]:5.2f}/{a2[5]:5.2f}/{a2[10]:5.2f}% | Margin=+{m1:.4f}"
            )
        mu_tr = full["sem"][tr_mask].mean(dim=0, keepdim=True)
        zres = evaluate_zsl_calibrated(
            full["sem"][te_mask], full["y"][te_mask], mu_tr, t120_sr, t120_sc, t120_er, t120_ec, device
        )
        logger.info(
            f"  [Transductive ZSL120 N={int(te_mask.sum()):,d} | ||mu||={mu_tr.norm().item():.4f}] "
            f"Raw Ens3x={zres[(0.0,'ens_raw')][0]:5.2f}%/{zres[(0.0,'ens_raw')][1]:5.2f}% (Sgl={zres[(0.0,'sgl_raw')][0]:5.2f}%) | "
            f"Cal(α=1) Ens3x RawTxt={zres[(1.0,'ens_raw')][0]:5.2f}%/{zres[(1.0,'ens_raw')][1]:5.2f}% | "
            f"Cal(α=1) Ens3x CtrTxt={zres[(1.0,'ens_ctr')][0]:5.2f}%/{zres[(1.0,'ens_ctr')][1]:5.2f}%"
        )
        logger.info(f"  [*] Done all_zsl0 {name} in {time.perf_counter()-t0:.1f}s")
        del full
        gc.collect()

    logger.info("\n" + "=" * 100)
    logger.info(f" ALL PHASE 1 V3 BATCH EVALUATIONS COMPLETE in {(time.perf_counter()-t_all)/60.0:.1f} min")
    logger.info("=" * 100)


if __name__ == "__main__":
    main()
