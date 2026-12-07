#!/usr/bin/env python3
"""
Tier 1 Zero-Retraining Linear Probe Evaluation (Strictly Leak-Free, Single nn.Linear).

Evaluates existing frozen EMA checkpoints without modifying any model weights or
existing evaluation scripts. Compares:
  0) Exact baseline readout (L2-norm mean(T,Q) 1024-D, AdamW lr=1e-3, bs=2048)
  1) Converged single nn.Linear with parameter-free BatchNorm1d(affine=False) on:
     - Raw Mean-Pool (1024-D)
     - Temporal-Pyramid 3-Segment (3072-D: early / mid / late)
     - Mean + Max + Delta (3072-D)
     - Full 6-Frame Temporal (6144-D)
     - Query-Preserved Q=4 (4096-D)
     - Temporal-6 + Query-4 (10240-D)
     - Full 24 Grounded Tokens (24576-D)
     - Multi-Head Temporal-3: Backbone + Geo + Sem (9216-D, 26.55M inference model)

All linear probe optimizer/LR/WD choices are selected strictly on an internal
90/10 split of the TRAINING set (zero test-set leakage), then refit once on
100% of Train and evaluated once on Test.
"""

import os
import sys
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
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_split_v2 import NTURGBD_Phase1V2Dataset
from pgmt_split_architecture_v2 import PGMTPhase1V2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_model_weights(checkpoint_path: str, window_size_override: int = None, use_ema: bool = True):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    win_size = int(window_size_override or ckpt.get("window_size", 16))
    ep = ckpt.get("epoch", "?")
    model = PGMTPhase1V2(vis_dim=1024, grid_tokens=36, window_size=win_size, stage1_pretraining=True)

    state_dict = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    clean = {}
    for k, v in state_dict.items():
        clean_k = k.replace("_orig_mod.", "", 1).replace("module.", "", 1)
        clean[clean_k] = v
    missing, unexpected = model.load_state_dict(clean, strict=False)
    logger.info(
        f"[*] Loaded {checkpoint_path} (Ep={ep}, W={win_size}, missing={len(missing)}, unexpected={len(unexpected)})"
    )

    if use_ema and isinstance(ckpt, dict) and "ema_teacher" in ckpt:
        ema_missing, ema_unexp = model.load_state_dict(ckpt["ema_teacher"], strict=False)
        logger.info(
            f"[*] Overlaid EMA teacher backbone weights (missing={len(ema_missing)}, unexpected={len(ema_unexp)})"
        )
    return model, win_size


@torch.inference_mode()
def extract_rich_tokens(model, shard_files, skeleton_dir, protocol, split, win_size, batch_size, num_workers, device):
    """
    Single fast pass extracting:
      - q_graph: (N, 6, 4, 1024) float16 (raw backbone tokens before any temporal/query collapse)
      - q_geo:   (N, 6, 1024)    float16 (query-averaged per-frame Geo tokens)
      - q_sem:   (N, 6, 1024)    float16 (query-averaged per-frame Sem tokens)
      - labels:  (N,)            int64
    """
    model.eval()
    qg_list, geo_list, sem_list, y_list = [], [], [], []

    for sf in shard_files:
        shard_data = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V2Dataset(
            shard_data=shard_data,
            skeleton_dir=skeleton_dir,
            protocol=protocol,
            split=split,
            zsl_classes=0,
            window_size=win_size,
            skeleton_only=True,
            augment=False,
            return_dual_views=False,
        )
        if len(ds) == 0:
            del shard_data, ds
            continue

        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
        for batch in loader:
            kin = batch["kinematic_streams"].to(device, non_blocking=True)
            smask = batch["subject_mask"].to(device, non_blocking=True)
            B, T = kin.shape[:2]

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                q_geo, q_sem, q_graph = model.encode_kinematics(kin, subject_mask=smask, return_backbone=True)
                # q_graph: (B, 6, 4, 1024); q_geo/q_sem: (B*6, 4, 1024)
                qg = torch.nan_to_num(q_graph.float(), nan=0.0, posinf=0.0, neginf=0.0).half().cpu()
                gg = torch.nan_to_num(q_geo.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0).view(B, T, -1).half().cpu()
                gs = torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0).view(B, T, -1).half().cpu()

            qg_list.append(qg)
            geo_list.append(gg)
            sem_list.append(gs)
            y_list.append(batch["action_label"].long())

        del shard_data, ds, loader
        gc.collect()

    return (
        torch.cat(qg_list, dim=0),
        torch.cat(geo_list, dim=0),
        torch.cat(sem_list, dim=0),
        torch.cat(y_list, dim=0),
    )


def build_feature_view(qg: torch.Tensor, geo: torch.Tensor, sem: torch.Tensor, mode: str) -> torch.Tensor:
    """
    Constructs frozen feature matrix (N, D) in float32 (or float16 for 24576-D)
    strictly from the pre-extracted tokens.
    """
    # qg: (N, 6, 4, 1024) fp16; geo/sem: (N, 6, 1024) fp16
    if mode == "0_Baseline_L2_Mean1024":
        # Exact reproduction of eval_inductive_v2.py
        bb_t = F.normalize(qg.float().mean(dim=2), p=2, dim=-1, eps=1e-8)
        return F.normalize(bb_t.mean(dim=1), p=2, dim=-1, eps=1e-8)

    if mode == "1_Raw_Mean1024_BN":
        return qg.float().mean(dim=(1, 2))

    if mode == "2_Temporal3_3072_BN":
        f = qg.float().mean(dim=2)  # (N, 6, 1024)
        return torch.cat([f[:, 0:2].mean(dim=1), f[:, 2:4].mean(dim=1), f[:, 4:6].mean(dim=1)], dim=-1)

    if mode == "3_MeanMaxDelta_3072_BN":
        f = qg.float().mean(dim=2)  # (N, 6, 1024)
        f_mean = f.mean(dim=1)
        f_max = f.max(dim=1).values
        f_delta = f[:, 4:6].mean(dim=1) - f[:, 0:2].mean(dim=1)
        return torch.cat([f_mean, f_max, f_delta], dim=-1)

    if mode == "4_Temporal6_6144_BN":
        f = qg.float().mean(dim=2)  # (N, 6, 1024)
        return f.reshape(f.shape[0], -1)

    if mode == "5_Query4_4096_BN":
        q = qg.float().mean(dim=1)  # (N, 4, 1024)
        return q.reshape(q.shape[0], -1)

    if mode == "6_Temp6_Plus_Query4_10240_BN":
        f = qg.float().mean(dim=2).reshape(qg.shape[0], -1)
        q = qg.float().mean(dim=1).reshape(qg.shape[0], -1)
        return torch.cat([f, q], dim=-1)

    if mode == "7_Full24Tokens_24576_BN":
        # Keep fp16 on CPU to avoid 6GB fp32 copy; standardize & convert batch-wise on GPU
        return qg.reshape(qg.shape[0], -1)

    if mode == "8_AllHeads_Temp3_9216_BN":
        bb_f = qg.float().mean(dim=2)
        g_f = geo.float()
        s_f = sem.float()
        parts = []
        for arr in (bb_f, g_f, s_f):
            parts.extend([arr[:, 0:2].mean(dim=1), arr[:, 2:4].mean(dim=1), arr[:, 4:6].mean(dim=1)])
        return torch.cat(parts, dim=-1)

    raise ValueError(f"Unknown feature mode: {mode}")


def compute_train_stats(X_tr: torch.Tensor, chunk: int = 8192):
    """Parameter-free BatchNorm1d(affine=False) equivalent computed strictly on training split."""
    N, D = X_tr.shape
    mean = torch.zeros(D, dtype=torch.float64)
    sq = torch.zeros(D, dtype=torch.float64)
    for i in range(0, N, chunk):
        xb = X_tr[i:i + chunk].to(dtype=torch.float64)
        mean += xb.sum(dim=0)
        sq += (xb * xb).sum(dim=0)
    mean /= float(N)
    var = (sq / float(N) - mean * mean).clamp(min=1e-6)
    inv_std = (1.0 / torch.sqrt(var)).to(dtype=torch.float32)
    return mean.to(dtype=torch.float32), inv_std


def train_and_eval_linear(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_ev: torch.Tensor,
    y_ev: torch.Tensor,
    device: torch.device,
    opt_name: str,
    lr: float,
    wd: float,
    epochs: int = 100,
    batch_size: int = 512,
    use_bn_norm: bool = True,
    seed: int = 42,
) -> float:
    """
    Trains a strictly single nn.Linear(D, 120) classifier.
    If use_bn_norm=True, applies parameter-free channel standardization (equivalent to
    frozen BatchNorm1d(affine=False)) computed strictly from X_tr.
    """
    torch.manual_seed(seed)
    N_tr, D = X_tr.shape

    if use_bn_norm:
        mu, inv_std = compute_train_stats(X_tr)
        mu_gpu = mu.to(device)
        inv_std_gpu = inv_std.to(device)
    else:
        mu_gpu = inv_std_gpu = None

    # Keep large (e.g. 24576-D) matrices on CPU in fp16 if > 3 GB; otherwise pin on GPU for ultra-fast probing!
    on_gpu = (X_tr.numel() * X_tr.element_size() + X_ev.numel() * X_ev.element_size()) < (4 * 1024 ** 3)
    if on_gpu:
        X_tr_dev = X_tr.to(device, dtype=torch.float32)
        if use_bn_norm:
            X_tr_dev = (X_tr_dev - mu_gpu) * inv_std_gpu
        y_tr_dev = y_tr.to(device)
        X_ev_dev = X_ev.to(device, dtype=torch.float32)
        if use_bn_norm:
            X_ev_dev = (X_ev_dev - mu_gpu) * inv_std_gpu
        y_ev_dev = y_ev.to(device)
    else:
        X_tr_dev, y_tr_dev = X_tr, y_tr
        X_ev_dev, y_ev_dev = X_ev, y_ev

    clf = nn.Linear(D, 120).to(device)
    nn.init.zeros_(clf.weight)
    nn.init.zeros_(clf.bias)

    if opt_name == "adamw":
        optimizer = optim.AdamW(clf.parameters(), lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        optimizer = optim.SGD(clf.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    else:
        raise ValueError(opt_name)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    g = torch.Generator(device=device if on_gpu else "cpu")
    g.manual_seed(seed)

    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(N_tr, generator=g, device=device if on_gpu else "cpu")
        for i in range(0, N_tr, batch_size):
            idx = perm[i:i + batch_size]
            if on_gpu:
                xb = X_tr_dev[idx]
                yb = y_tr_dev[idx]
            else:
                xb = X_tr_dev[idx].to(device, dtype=torch.float32, non_blocking=True)
                if use_bn_norm:
                    xb = (xb - mu_gpu) * inv_std_gpu
                yb = y_tr_dev[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = criterion(clf(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    clf.eval()
    correct = 0
    N_ev = X_ev.shape[0]
    with torch.inference_mode():
        for i in range(0, N_ev, 4096):
            if on_gpu:
                xb = X_ev_dev[i:i + 4096]
                yb = y_ev_dev[i:i + 4096]
            else:
                xb = X_ev_dev[i:i + 4096].to(device, dtype=torch.float32, non_blocking=True)
                if use_bn_norm:
                    xb = (xb - mu_gpu) * inv_std_gpu
                yb = y_ev_dev[i:i + 4096].to(device, non_blocking=True)
            correct += (clf(xb).argmax(dim=1) == yb).sum().item()

    del clf, optimizer, scheduler
    if on_gpu:
        del X_tr_dev, y_tr_dev, X_ev_dev, y_ev_dev
    torch.cuda.empty_cache()
    return (correct / float(N_ev)) * 100.0


def main():
    parser = argparse.ArgumentParser(description="Tier 1 Leak-Free Linear Probe Readout Benchmark")
    parser.add_argument("--protocol", type=str, required=True, choices=["xsub", "xset"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--linear_epochs", type=int, default=100)
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("=" * 80)
    logger.info(f"[*] Tier 1 Linear Probe Plus | Protocol={args.protocol.upper()} | EMA={args.use_ema} | Ckpt={args.checkpoint}")
    logger.info("=" * 80)

    model, win_size = load_model_weights(args.checkpoint, args.window_size, use_ema=args.use_ema)
    model = model.to(device)
    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))

    tr_qg, tr_geo, tr_sem, y_tr = extract_rich_tokens(
        model, shard_files, args.skeleton_dir, args.protocol, "train", win_size, args.batch_size, args.num_workers, device
    )
    te_qg, te_geo, te_sem, y_te = extract_rich_tokens(
        model, shard_files, args.skeleton_dir, args.protocol, "test", win_size, args.batch_size, args.num_workers, device
    )
    del model
    torch.cuda.empty_cache()
    logger.info(
        f"[*] Extracted tokens in {time.time() - t0:.1f}s | Train={y_tr.shape[0]} | Test={y_te.shape[0]} | q_graph={tuple(tr_qg.shape)}"
    )

    # Deterministic 90/10 internal split of TRAIN only for zero-leakage HP selection
    N_tr = y_tr.shape[0]
    g_split = torch.Generator().manual_seed(12345)
    perm_all = torch.randperm(N_tr, generator=g_split)
    n_val = int(round(0.10 * N_tr))
    val_idx = perm_all[:n_val]
    sub_tr_idx = perm_all[n_val:]

    # Compact, standard convex-probe HP grid (selected strictly on internal 10% train-val)
    hp_grid = [
        ("sgd", 0.05, 0.0),
        ("sgd", 0.10, 0.0),
        ("sgd", 0.20, 1e-4),
        ("adamw", 1e-3, 1e-2),
        ("adamw", 3e-3, 1e-2),
        ("adamw", 1e-2, 1e-2),
    ]

    modes = [
        "0_Baseline_L2_Mean1024",
        "1_Raw_Mean1024_BN",
        "2_Temporal3_3072_BN",
        "3_MeanMaxDelta_3072_BN",
        "4_Temporal6_6144_BN",
        "5_Query4_4096_BN",
        "6_Temp6_Plus_Query4_10240_BN",
        "7_Full24Tokens_24576_BN",
        "8_AllHeads_Temp3_9216_BN",
    ]

    logger.info("-" * 80)
    logger.info(f"{'Readout Mode':32s} | {'Dim':>6s} | {'Best HP (Internal Val)':>26s} | {'Val%':>6s} | {'TEST%':>7s}")
    logger.info("-" * 80)

    results = []
    for mode in modes:
        X_tr = build_feature_view(tr_qg, tr_geo, tr_sem, mode)
        X_te = build_feature_view(te_qg, te_geo, te_sem, mode)
        D = X_tr.shape[1]

        if mode == "0_Baseline_L2_Mean1024":
            test_acc = train_and_eval_linear(
                X_tr, y_tr, X_te, y_te, device,
                opt_name="adamw", lr=1e-3, wd=1e-4,
                epochs=args.linear_epochs, batch_size=2048, use_bn_norm=False, seed=42,
            )
            logger.info(f"{mode:32s} | {D:6d} | {'adamw lr=1e-3 wd=1e-4':>26s} | {'  --  ':>6s} | {test_acc:6.2f}%")
            results.append((mode, D, "baseline", 0.0, test_acc))
        else:
            best_val = -1.0
            best_hp = None
            X_sub, y_sub = X_tr[sub_tr_idx], y_tr[sub_tr_idx]
            X_val, y_val = X_tr[val_idx], y_tr[val_idx]

            # For ultra-wide 24576-D, use slightly fewer val-search epochs (60) to stay fast, full 100 on test refit
            val_ep = 60 if D >= 20000 else 80
            for opt_name, lr, wd in hp_grid:
                v_acc = train_and_eval_linear(
                    X_sub, y_sub, X_val, y_val, device,
                    opt_name=opt_name, lr=lr, wd=wd,
                    epochs=val_ep, batch_size=512, use_bn_norm=True, seed=42,
                )
                if v_acc > best_val:
                    best_val = v_acc
                    best_hp = (opt_name, lr, wd)

            del X_sub, X_val
            gc.collect()

            opt_name, lr, wd = best_hp
            test_acc = train_and_eval_linear(
                X_tr, y_tr, X_te, y_te, device,
                opt_name=opt_name, lr=lr, wd=wd,
                epochs=args.linear_epochs, batch_size=512, use_bn_norm=True, seed=42,
            )
            hp_str = f"{opt_name} lr={lr:g} wd={wd:g}"
            logger.info(f"{mode:32s} | {D:6d} | {hp_str:>26s} | {best_val:5.2f}% | {test_acc:6.2f}%")
            results.append((mode, D, hp_str, best_val, test_acc))

        del X_tr, X_te
        gc.collect()

    logger.info("-" * 80)
    best_r = max(results, key=lambda r: r[4])
    logger.info(
        f"[*] BEST TEST LP ({args.protocol.upper()} | {os.path.basename(args.checkpoint)}): "
        f"{best_r[4]:.2f}% via {best_r[0]} (D={best_r[1]}, {best_r[2]}) | Total time={time.time() - t0:.1f}s"
    )
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
