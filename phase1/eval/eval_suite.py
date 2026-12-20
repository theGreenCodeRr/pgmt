#!/usr/bin/env python3
"""
Isolated DS-GTA / Phase 1 V3 Full Evaluation Suite (Phase C Gate).

Single-pass per checkpoint over 23 NTU-120 shards computing:
  1. Apples-to-Apples V2 Frozen Linear Probe (1024-D L2-norm mean, AdamW lr=1e-3, bs=2048)
     + 1-NN & 5-NN for Backbone, Geo, Sem, and Fused (exact eval_inductive_v2.py protocol).
  2. Tier 1 Leak-Free Frozen Linear Probe (1024-D BN & 6144-D Temporal-6 BN, exact
     eval_linear_probe_plus.py protocol with 90/10 train-only HP selection).
  3. 120-Way Open-Vocabulary ZSL (exact phase1/common.py 3x Ensemble & Single Prompt).
  4. Strict Inductive Bidirectional Cross-Modal Retrieval (Skeleton <-> RGB: Geo, Fused, Sem;
     exact eval_retrieval_v2.py chunked protocol).
  5. Skeleton-Only BF16 Inference Latency & Throughput (B=1 and B=64) for the 28.47M V3 model.
"""

import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import gc
import glob
import time
import argparse
import logging

os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from phase1.dataset import NTURGBD_Phase1V3Dataset
from phase1.architecture import PGMTPhase1V3
from phase1.common import get_text_embeddings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)


def load_v3_checkpoint(ckpt_path: str, use_ema: bool = True):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    win_size = int(ckpt.get("window_size", 20))
    ep = ckpt.get("epoch", "?")
    model = PGMTPhase1V3(vis_dim=1024, grid_tokens=36, window_size=win_size, stage1_pretraining=True)

    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    clean = {k.replace("_orig_mod.", "", 1).replace("module.", "", 1): v for k, v in sd.items()}
    miss, unexp = model.load_state_dict(clean, strict=False)
    logger.info(
        f"[*] Loaded {ckpt_path} (Ep={ep}, W={win_size}, missing={len(miss)}, unexpected={len(unexp)})"
    )
    if use_ema and isinstance(ckpt, dict) and "ema_teacher" in ckpt:
        e_miss, e_unexp = model.load_state_dict(ckpt["ema_teacher"], strict=False)
        logger.info(
            f"[*] Overlaid Full-Head EMA weights (missing={len(e_miss)}, unexpected={len(e_unexp)})"
        )
    return model, win_size, ep


@torch.inference_mode()
def extract_train_features(model, shard_files, skeleton_dir, protocol, win_size, batch_size, num_workers, device):
    """Single skeleton-only pass over train shards extracting raw & L2-norm features."""
    model.eval()
    qg_raw_l = []
    bb_l, geo_l, sem_l, fus_l, y_l = [], [], [], [], []

    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd, skeleton_dir=skeleton_dir,
            protocol=protocol, split="train", zsl_classes=0,
            window_size=win_size, skeleton_only=True, augment=False, return_dual_views=False,
        )
        if len(ds) == 0:
            del sd, ds
            continue

        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        for batch in loader:
            kin = batch["kinematic_streams"].to(device, non_blocking=True)
            smask = batch["subject_mask"].to(device, non_blocking=True)
            B, T = kin.shape[:2]
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                q_geo, q_sem, q_graph = model.encode_kinematics(kin, subject_mask=smask, return_backbone=True)
                qg_f = torch.nan_to_num(q_graph.float(), nan=0.0, posinf=0.0, neginf=0.0)
                geo_t = F.normalize(torch.nan_to_num(q_geo.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)
                sem_t = F.normalize(torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)
                bb_t = F.normalize(qg_f.mean(dim=2), p=2, dim=-1, eps=1e-8)

            # Save query-averaged (B, 6, 1024) fp16 for Tier 1 1024-D & 6144-D BN probes
            qg_raw_l.append(qg_f.mean(dim=2).half().cpu())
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

    return {
        "t6_raw": torch.cat(qg_raw_l, dim=0),  # (N_tr, 6, 1024) fp16
        "bb": torch.cat(bb_l, dim=0),
        "geo": torch.cat(geo_l, dim=0),
        "sem": torch.cat(sem_l, dim=0),
        "fus": torch.cat(fus_l, dim=0),
        "y": torch.cat(y_l, dim=0),
    }


@torch.inference_mode()
def extract_test_features_and_visual(model, shard_files, skeleton_dir, protocol, win_size, batch_size, num_workers, device):
    """Single multimodal pass over test shards extracting skeleton & visual features simultaneously."""
    model.eval()
    qg_raw_l = []
    bb_l, g_geo_l, g_sem_l, g_fus_l = [], [], [], []
    v_geo_l, v_sem_l, y_l = [], [], []

    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd, skeleton_dir=skeleton_dir,
            protocol=protocol, split="test", zsl_classes=0,
            window_size=win_size, skeleton_only=False, augment=False, return_dual_views=False,
        )
        if len(ds) == 0:
            del sd, ds
            continue

        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        for batch in loader:
            B, T = batch["kinematic_streams"].shape[:2]
            batch_gpu = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(batch_gpu, run_ssl_heavy=False)

            qg_f = torch.nan_to_num(out["q_graph"].float(), nan=0.0, posinf=0.0, neginf=0.0)
            qg_raw_l.append(qg_f.mean(dim=2).half().cpu())

            bb_t = F.normalize(qg_f.mean(dim=2), p=2, dim=-1, eps=1e-8)
            bb_c = F.normalize(bb_t.mean(dim=1), p=2, dim=-1, eps=1e-8)

            # Match eval_retrieval_v2.py & eval_inductive_v2.py exact clip pooling
            gg = F.normalize(out["info_nce_graph_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            vg = F.normalize(out["info_nce_visual_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            gs = F.normalize(out["info_nce_graph_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            vs = F.normalize(out["info_nce_visual_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            gf = F.normalize(torch.cat([gg, gs], dim=-1), p=2, dim=-1, eps=1e-8)

            bb_l.append(bb_c.cpu())
            g_geo_l.append(gg.cpu())
            g_sem_l.append(gs.cpu())
            g_fus_l.append(gf.cpu())
            v_geo_l.append(vg.cpu())
            v_sem_l.append(vs.cpu())
            y_l.append(batch["action_label"].long())

        del sd, ds, loader
        gc.collect()

    v_geo = torch.cat(v_geo_l, dim=0)
    v_sem = torch.cat(v_sem_l, dim=0)
    v_fus = F.normalize(torch.cat([v_geo, v_sem], dim=-1), p=2, dim=-1, eps=1e-8)

    return {
        "t6_raw": torch.cat(qg_raw_l, dim=0),
        "bb": torch.cat(bb_l, dim=0),
        "geo": torch.cat(g_geo_l, dim=0),
        "sem": torch.cat(g_sem_l, dim=0),
        "fus": torch.cat(g_fus_l, dim=0),
        "v_geo": v_geo,
        "v_sem": v_sem,
        "v_fus": v_fus,
        "y": torch.cat(y_l, dim=0),
    }


@torch.inference_mode()
def evaluate_knn(train_x, train_y, test_x, test_y, device, k=1, batch_size=1024):
    train_x = train_x.to(device)
    train_y = train_y.to(device)
    test_y = test_y.to(device)
    preds = []
    for i in range(0, test_x.shape[0], batch_size):
        tb = test_x[i:i + batch_size].to(device)
        sim = torch.matmul(tb, train_x.T)
        _, topk_idx = sim.topk(k, dim=1)
        topk_y = train_y[topk_idx]
        bp = topk_y.squeeze(1) if k == 1 else torch.mode(topk_y, dim=1)[0]
        preds.append(bp)
    return (torch.cat(preds, dim=0) == test_y).float().mean().item() * 100.0


def evaluate_baseline_lp(train_x, train_y, test_x, test_y, device, epochs=100):
    """Exact reproduction of eval_inductive_v2.py: single nn.Linear, AdamW lr=1e-3, wd=1e-4, bs=2048."""
    torch.manual_seed(42)
    clf = nn.Linear(train_x.shape[1], 120).to(device)
    nn.init.zeros_(clf.weight)
    nn.init.zeros_(clf.bias)
    optimizer = optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    X_tr = train_x.to(device)
    y_tr = train_y.to(device)
    X_te = test_x.to(device)
    y_te = test_y.to(device)
    N = X_tr.shape[0]
    g = torch.Generator(device=device).manual_seed(42)

    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g, device=device)
        for i in range(0, N, 2048):
            idx = perm[i:i + 2048]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(clf(X_tr[idx]), y_tr[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    clf.eval()
    with torch.inference_mode():
        acc = (clf(X_te).argmax(dim=1) == y_te).float().mean().item() * 100.0
    del clf, optimizer, scheduler, X_tr, y_tr, X_te, y_te
    return acc


def compute_train_stats(X_tr: torch.Tensor):
    X64 = X_tr.to(dtype=torch.float64)
    mean = X64.mean(dim=0)
    var = (X64.var(dim=0, unbiased=False)).clamp(min=1e-6)
    return mean.to(torch.float32), (1.0 / torch.sqrt(var)).to(torch.float32)


def train_and_eval_bn_linear(X_tr, y_tr, X_ev, y_ev, device, opt_name, lr, wd, epochs=100, batch_size=512, seed=42):
    """Exact reproduction of eval_linear_probe_plus.py: train-only parameter-free BN + single nn.Linear."""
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
        optimizer = optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    else:
        optimizer = optim.SGD(clf.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    N = X_tr_g.shape[0]
    g = torch.Generator(device=device).manual_seed(seed)
    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(clf(X_tr_g[idx]), y_tr_g[idx])
            loss.backward()
            optimizer.step()
        scheduler.step()

    clf.eval()
    with torch.inference_mode():
        acc = (clf(X_ev_g).argmax(dim=1) == y_ev_g).float().mean().item() * 100.0
    del clf, optimizer, scheduler, X_tr_g, y_tr_g, X_ev_g, y_ev_g
    torch.cuda.empty_cache()
    return acc


def run_tier1_lp(X_tr, y_tr, X_te, y_te, device, epochs=100):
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
            best_val = v_acc
            best_hp = (opt_name, lr, wd)

    test_acc = train_and_eval_bn_linear(
        X_tr, y_tr, X_te, y_te, device, best_hp[0], best_hp[1], best_hp[2],
        epochs=epochs, batch_size=512, seed=42,
    )
    return best_hp, best_val, test_acc


@torch.inference_mode()
def evaluate_zsl_120(g_sem, y_te, text_single, text_ens, device):
    gs = g_sem.to(device)
    yt = y_te.to(device)
    out = {}
    for name, txt in [("single", text_single), ("ens3x", text_ens)]:
        logits = gs @ txt.T
        top5 = logits.topk(5, dim=-1).indices
        t1 = (top5[:, 0] == yt).float().mean().item() * 100.0
        t5 = (top5 == yt.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
        tcos = logits.gather(1, yt.unsqueeze(1)).mean().item()
        out[name] = (t1, t5, tcos)
    return out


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
def benchmark_inference_throughput(model, win_size, device):
    model.eval()
    results = {}
    for bs in (1, 64):
        kin = torch.randn(bs, 6, 4, win_size, 2, 25, 3, device=device, dtype=torch.float32)
        smask = torch.ones(bs, 6, win_size, 2, device=device, dtype=torch.bool)
        for _ in range(20):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model.encode_kinematics(kin, subject_mask=smask, return_backbone=True)
        torch.cuda.synchronize(device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        iters = 100
        start_ev.record()
        for _ in range(iters):
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _ = model.encode_kinematics(kin, subject_mask=smask, return_backbone=True)
        end_ev.record()
        torch.cuda.synchronize(device)
        total_ms = start_ev.elapsed_time(end_ev)
        ms_per_batch = total_ms / iters
        ms_per_clip = ms_per_batch / bs
        fps_clips = 1000.0 / ms_per_clip
        results[bs] = (ms_per_batch, ms_per_clip, fps_clips)
    return results


def main():
    parser = argparse.ArgumentParser(description="DS-GTA Phase 1 V3 Full Phase C Evaluation Suite")
    parser.add_argument("--protocol", type=str, default="xsub", choices=["xsub", "xset"])
    parser.add_argument("--checkpoints", nargs="+", required=True)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--feature_dir", type=str, default="/tmp/feature_cache")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--linear_epochs", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    feat_dir = args.feature_dir
    if not (os.path.isdir(feat_dir) and len(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt"))) >= 23):
        feat_dir = "/nashome/nurul/PGMT_Code/offline_features/ntu"
    skel_dir = args.skeleton_dir
    if not (os.path.isdir(skel_dir) and len(os.listdir(skel_dir)) > 10000):
        skel_dir = "/nashome/nurul/datasets/ntu_rgbd/skeleton"
    shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))

    logger.info("=" * 88)
    logger.info(f"[*] DS-GTA V3 Phase C Full Evaluation Suite | Protocol={args.protocol.upper()} | EMA={args.use_ema}")
    logger.info(f"[*] Node={os.uname().nodename} | GPU={torch.cuda.get_device_name(0)} | Shards={len(shard_files)} ({feat_dir})")
    logger.info(f"[*] Checkpoints ({len(args.checkpoints)}): {args.checkpoints}")
    logger.info("=" * 88)

    text_single, text_ens = get_text_embeddings(device, list(range(120)))
    logger.info(f"[*] Loaded SigLIP-Large 120-class text embeddings: single={tuple(text_single.shape)}, ens3x={tuple(text_ens.shape)}")

    throughput_done = False
    summary_rows = []

    for ckpt_path in args.checkpoints:
        t_ckpt0 = time.perf_counter()
        logger.info("\n" + "#" * 88)
        logger.info(f" EVALUATING CHECKPOINT: {ckpt_path}")
        logger.info("#" * 88)

        model, win_size, ep = load_v3_checkpoint(ckpt_path, use_ema=args.use_ema)
        model = model.to(device).eval()

        if not throughput_done:
            inf_params = sum(
                sum(p.numel() for p in m.parameters())
                for m in (model.kinematic_encoder, model.temporal_pooler, model.clip_temporal, model.geo_head, model.sem_head)
            )
            tp = benchmark_inference_throughput(model, win_size, device)
            logger.info("-" * 88)
            logger.info(f"[THROUGHPUT] V3 Skeleton-Only BF16 Inference ({inf_params/1e6:.2f}M params, {torch.cuda.get_device_name(0)}):")
            for bs, (msb, msc, fps) in tp.items():
                logger.info(f"  Batch={bs:2d} -> {msb:6.2f} ms/batch | {msc:6.3f} ms/clip | {fps:8.1f} clips/sec (FPS)")
            logger.info("-" * 88)
            throughput_done = True

        t_ext0 = time.perf_counter()
        tr = extract_train_features(model, shard_files, skel_dir, args.protocol, win_size, args.batch_size, args.num_workers, device)
        te = extract_test_features_and_visual(model, shard_files, skel_dir, args.protocol, win_size, args.batch_size, args.num_workers, device)
        logger.info(
            f"[*] Feature extraction complete in {time.perf_counter() - t_ext0:.1f}s | "
            f"Train N={tr['y'].shape[0]:,d} | Test N={te['y'].shape[0]:,d}"
        )
        del model
        torch.cuda.empty_cache()

        # 1. Apples-to-Apples V2 Baseline LP (1024-D L2) + 1-NN / 5-NN
        logger.info("--- [1] Apples-to-Apples V2 Protocol (L2-Norm Mean, AdamW lr=1e-3, bs=2048) ---")
        base_lp = {}
        base_knn1 = {}
        for tag in ("bb", "geo", "sem", "fus"):
            k1 = evaluate_knn(tr[tag], tr["y"], te[tag], te["y"], device, k=1)
            k5 = evaluate_knn(tr[tag], tr["y"], te[tag], te["y"], device, k=5)
            lp = evaluate_baseline_lp(tr[tag], tr["y"], te[tag], te["y"], device, epochs=args.linear_epochs)
            base_lp[tag] = lp
            base_knn1[tag] = k1
            logger.info(f"  [{tag.upper():<5}] 1-NN: {k1:5.2f}% | 5-NN: {k5:5.2f}% | Linear Probe ({args.linear_epochs} ep): {lp:5.2f}%")

        # 2. Tier 1 Leak-Free Frozen Linear Probe (1024-D BN & 6144-D Temporal-6 BN)
        logger.info("--- [2] Tier 1 Leak-Free Frozen Linear Probe (Train-Only BN + 90/10 HP Select) ---")
        X_tr_1024 = tr["t6_raw"].float().mean(dim=1)
        X_te_1024 = te["t6_raw"].float().mean(dim=1)
        hp1, val1, acc_1024_bn = run_tier1_lp(X_tr_1024, tr["y"], X_te_1024, te["y"], device, epochs=args.linear_epochs)
        logger.info(f"  [1_Raw_Mean1024_BN  ] BestHP={hp1} (Val={val1:5.2f}%) -> TEST: {acc_1024_bn:5.2f}%")

        X_tr_6144 = tr["t6_raw"].float().reshape(tr["t6_raw"].shape[0], -1)
        X_te_6144 = te["t6_raw"].float().reshape(te["t6_raw"].shape[0], -1)
        hp6, val6, acc_6144_bn = run_tier1_lp(X_tr_6144, tr["y"], X_te_6144, te["y"], device, epochs=args.linear_epochs)
        logger.info(f"  [4_Temporal6_6144_BN] BestHP={hp6} (Val={val6:5.2f}%) -> TEST: {acc_6144_bn:5.2f}%")
        del X_tr_1024, X_te_1024, X_tr_6144, X_te_6144

        # 3. 120-Way Open-Vocab ZSL
        logger.info(f"--- [3] 120-Way Open-Vocabulary ZSL (N={te['y'].shape[0]:,d}, 0 Labels | Ref Frozen RGB SigLIP: 7.80% / 30.45%) ---")
        zsl = evaluate_zsl_120(te["sem"], te["y"], text_single, text_ens, device)
        logger.info(
            f"  [Single Prompt] Top-1: {zsl['single'][0]:5.2f}% | Top-5: {zsl['single'][1]:5.2f}% | TrueTextCos: {zsl['single'][2]:.4f}"
        )
        logger.info(
            f"  [Ensemble 3x  ] Top-1: {zsl['ens3x'][0]:5.2f}% | Top-5: {zsl['ens3x'][1]:5.2f}% | TrueTextCos: {zsl['ens3x'][2]:.4f}"
        )

        # 4. Strict Inductive Bidirectional Retrieval
        logger.info(f"--- [4] Strict Inductive Bidirectional Retrieval (N={te['y'].shape[0]:,d}) ---")
        ret_geo_s2r = None
        for tag, g_pool, v_pool in [("Geo", te["geo"], te["v_geo"]), ("Fused", te["fus"], te["v_fus"]), ("Sem", te["sem"], te["v_sem"])]:
            g2v_acc, g2v_pos, g2v_neg, g2v_m = compute_chunked_retrieval(g_pool, v_pool, device=device)
            v2g_acc, v2g_pos, v2g_neg, v2g_m = compute_chunked_retrieval(v_pool, g_pool, device=device)
            if tag == "Geo":
                ret_geo_s2r = (g2v_acc[1], g2v_acc[10], v2g_acc[1], v2g_acc[10], g2v_m)
            logger.info(
                f"  [{tag:<5}] Skel->RGB | Top-1: {g2v_acc[1]:6.2f}% | Top-5: {g2v_acc[5]:6.2f}% | "
                f"Top-10: {g2v_acc[10]:6.2f}% | Pos/Neg: {g2v_pos:.4f}/{g2v_neg:.4f} (Margin: +{g2v_m:.4f})"
            )
            logger.info(
                f"  [{tag:<5}] RGB->Skel | Top-1: {v2g_acc[1]:6.2f}% | Top-5: {v2g_acc[5]:6.2f}% | "
                f"Top-10: {v2g_acc[10]:6.2f}% | Pos/Neg: {v2g_pos:.4f}/{v2g_neg:.4f} (Margin: +{v2g_m:.4f})"
            )

        summary_rows.append({
            "ckpt": os.path.basename(ckpt_path),
            "ep": ep,
            "lp_base_bb": base_lp["bb"],
            "knn1_bb": base_knn1["bb"],
            "lp_1024_bn": acc_1024_bn,
            "lp_6144_bn": acc_6144_bn,
            "zsl_ens_t1": zsl["ens3x"][0],
            "zsl_ens_t5": zsl["ens3x"][1],
            "ret_geo_s2r_t1": ret_geo_s2r[0],
            "ret_geo_s2r_t10": ret_geo_s2r[1],
            "ret_geo_r2s_t1": ret_geo_s2r[2],
            "ret_geo_margin": ret_geo_s2r[4],
        })
        logger.info(f"[*] Finished {os.path.basename(ckpt_path)} in {time.perf_counter() - t_ckpt0:.1f}s")
        del tr, te
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("\n" + "=" * 112)
    logger.info(f" PHASE C SUMMARY TABLE ({args.protocol.upper()} | EMA={args.use_ema})")
    logger.info("=" * 112)
    logger.info(
        f"{'Checkpoint':16s} | {'Ep':>3s} | {'1-NN':>6s} | {'Base1024':>8s} | {'BN1024':>7s} | {'BN6144':>7s} | "
        f"{'ZSL3x T1/T5':>13s} | {'Geo S->R T1/T10':>15s} | {'R->S T1':>7s}"
    )
    logger.info("-" * 112)
    for r in summary_rows:
        logger.info(
            f"{r['ckpt']:16s} | {str(r['ep']):>3s} | {r['knn1_bb']:5.2f}% | {r['lp_base_bb']:7.2f}% | "
            f"{r['lp_1024_bn']:6.2f}% | {r['lp_6144_bn']:6.2f}% | "
            f"{r['zsl_ens_t1']:5.2f}%/{r['zsl_ens_t5']:5.2f}% | "
            f"{r['ret_geo_s2r_t1']:6.2f}%/{r['ret_geo_s2r_t10']:6.2f}% | {r['ret_geo_r2s_t1']:6.2f}%"
        )
    logger.info("=" * 112)


if __name__ == "__main__":
    main()
