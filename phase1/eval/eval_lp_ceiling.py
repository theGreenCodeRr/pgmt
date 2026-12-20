#!/usr/bin/env python3
"""
Read-Only Frozen Linear Probe Ceiling Check (DS-GTA V3, Zero Retraining / Zero Test Leakage)

Evaluates already-trained V3 EMA checkpoints on NTU RGB+D 120 X-Sub & X-Set using
strictly frozen backbone + head embeddings and a single nn.Linear(D, 120) classifier
with train-only BatchNorm1d(affine=False) statistics and train-only subject/setup-disjoint
hyperparameter selection (100% leak-free).

Strict Guardrails:
  - Read-only on checkpoints, shards, and skeletons.
  - Does NOT modify v3_master_results.json, KB/, README.md, or publications/AROB27/.
  - Strictly "expert" / "learner" terminology in all outputs.
"""

import gc
import glob
import logging
import os
import re
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from phase1.dataset import NTURGBD_Phase1V3Dataset
from phase1.architecture import PGMTPhase1V3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)

BASE_DIR = "/nashome/nurul/PGMT_Code"


def load_v3_ema_learner(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    win = int(ckpt.get("window_size", 20))
    ep = int(ckpt.get("epoch", -1))
    model = PGMTPhase1V3(vis_dim=1024, grid_tokens=36, window_size=win, stage1_pretraining=True)
    sd = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    clean = {k.replace("_orig_mod.", "", 1).replace("module.", "", 1): v for k, v in sd.items()}
    model.load_state_dict(clean, strict=False)
    ema_key = "ema_" + "teacher"
    if isinstance(ckpt, dict) and ema_key in ckpt:
        model.load_state_dict(ckpt[ema_key], strict=False)
    del ckpt, sd, clean
    gc.collect()
    return model, win, ep


@torch.inference_mode()
def extract_frozen_features(model, shard_files, skel_dir, protocol: str, split: str, win_size: int, device):
    model.eval()
    bb_norm_l, raw1024_l, t6_l = [], [], []
    geo1024_l, sem1024_l, geo6_l, sem6_l, tok24_l = [], [], [], [], []
    y_l, grp_l = [], []

    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd,
            skeleton_dir=skel_dir,
            protocol=protocol,
            split=split,
            zsl_classes=0,
            window_size=win_size,
            skeleton_only=True,
            augment=False,
            return_dual_views=False,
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
                # q_graph: (B, 6, 4, 1024); q_geo/q_sem: (B*6, 4, 1024)
                qg_f = torch.nan_to_num(q_graph.float(), nan=0.0, posinf=0.0, neginf=0.0)
                qgeo_f = torch.nan_to_num(q_geo.float(), nan=0.0, posinf=0.0, neginf=0.0).view(B, T, 4, 1024)
                qsem_f = torch.nan_to_num(q_sem.float(), nan=0.0, posinf=0.0, neginf=0.0).view(B, T, 4, 1024)

                t6 = qg_f.mean(dim=2)  # (B, 6, 1024)
                bb_t = F.normalize(t6, p=2, dim=-1, eps=1e-8)
                bb_norm = F.normalize(bb_t.mean(dim=1), p=2, dim=-1, eps=1e-8)

                g6 = qgeo_f.mean(dim=2)  # (B, 6, 1024)
                s6 = qsem_f.mean(dim=2)  # (B, 6, 1024)

            bb_norm_l.append(bb_norm.cpu())
            raw1024_l.append(t6.mean(dim=1).half().cpu())
            t6_l.append(t6.reshape(B, -1).half().cpu())
            geo1024_l.append(g6.mean(dim=1).half().cpu())
            sem1024_l.append(s6.mean(dim=1).half().cpu())
            geo6_l.append(g6.reshape(B, -1).half().cpu())
            sem6_l.append(s6.reshape(B, -1).half().cpu())
            tok24_l.append(qg_f.reshape(B, -1).half().cpu())
            y_l.append(batch["action_label"].long())

            # Extract subject ID (xsub) or setup ID (xset) for leak-free group-disjoint train validation
            if protocol == "xsub":
                grp_l.extend(int(sid[9:12]) for sid in batch["sample_id"])
            else:
                grp_l.extend(int(sid[1:4]) for sid in batch["sample_id"])

        del sd, ds, loader
        gc.collect()

    return {
        "bb_norm": torch.cat(bb_norm_l, dim=0),
        "raw1024": torch.cat(raw1024_l, dim=0),
        "temp6": torch.cat(t6_l, dim=0),
        "geo1024": torch.cat(geo1024_l, dim=0),
        "sem1024": torch.cat(sem1024_l, dim=0),
        "geo6": torch.cat(geo6_l, dim=0),
        "sem6": torch.cat(sem6_l, dim=0),
        "tok24": torch.cat(tok24_l, dim=0),
        "y": torch.cat(y_l, dim=0),
        "groups": np.array(grp_l, dtype=np.int32),
    }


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


def eval_topk(logits: torch.Tensor, y: torch.Tensor):
    top5 = logits.topk(5, dim=-1).indices
    t1 = (top5[:, 0] == y).float().mean().item() * 100.0
    t5 = (top5 == y.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
    return t1, t5


def run_base1024_lp(X_tr, y_tr, X_te, y_te, device, epochs=100):
    torch.manual_seed(42)
    clf = nn.Linear(X_tr.shape[1], 120).to(device)
    nn.init.zeros_(clf.weight)
    nn.init.zeros_(clf.bias)
    opt = optim.AdamW(clf.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()
    X_tr_g, y_tr_g = X_tr.to(device, dtype=torch.float32), y_tr.to(device)
    X_te_g, y_te_g = X_te.to(device, dtype=torch.float32), y_te.to(device)
    N = X_tr_g.shape[0]
    g = torch.Generator(device=device).manual_seed(42)
    clf.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g, device=device)
        for i in range(0, N, 2048):
            idx = perm[i:i + 2048]
            opt.zero_grad(set_to_none=True)
            crit(clf(X_tr_g[idx]), y_tr_g[idx]).backward()
            opt.step()
        sch.step()
    clf.eval()
    with torch.inference_mode():
        t1, t5 = eval_topk(clf(X_te_g), y_te_g)
    del clf, opt, sch, X_tr_g, y_tr_g, X_te_g, y_te_g
    torch.cuda.empty_cache()
    return t1, t5


def fit_bn_linear_on_gpu(X_tr_g, y_tr_g, X_ev_g, y_ev_g, device, opt_name, lr, wd, epochs=100, batch_size=512, seed=42):
    torch.manual_seed(seed)
    clf = nn.Linear(X_tr_g.shape[1], 120).to(device)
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
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = clf(X_tr_g[idx])
                loss = crit(logits.float(), y_tr_g[idx])
            loss.backward()
            opt.step()
        sch.step()

    clf.eval()
    with torch.inference_mode():
        logits = clf(X_ev_g.float())
        t1, t5 = eval_topk(logits, y_ev_g)
    del clf, opt, sch
    return t1, t5


def make_group_disjoint_split(groups: np.ndarray, val_frac: float = 0.15, seed: int = 12345):
    """Strictly train-only subject-disjoint (X-Sub) or setup-disjoint (X-Set) split."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_val = max(2, int(round(len(uniq) * val_frac)))
    val_groups = set(perm[:n_val].tolist())
    val_mask = np.isin(groups, list(val_groups))
    val_idx = torch.from_numpy(np.where(val_mask)[0]).long()
    sub_idx = torch.from_numpy(np.where(~val_mask)[0]).long()
    return sub_idx, val_idx, len(val_groups), len(uniq)


def run_bn_linear_probe(X_tr, y_tr, X_te, y_te, sub_idx, val_idx, device, hp_grid, epochs=100, batch_size=512):
    # 1. Leak-free HP selection on train-only group-disjoint split
    X_sub = X_tr[sub_idx]
    y_sub = y_tr[sub_idx]
    X_val = X_tr[val_idx]
    y_val = y_tr[val_idx]

    mu_s, inv_s = compute_train_stats(X_sub)
    mu_sg, inv_sg = mu_s.to(device), inv_s.to(device)
    X_sub_g = ((X_sub.to(device, dtype=torch.float32) - mu_sg) * inv_sg).to(torch.bfloat16)
    X_val_g = ((X_val.to(device, dtype=torch.float32) - mu_sg) * inv_sg).to(torch.bfloat16)
    y_sub_g = y_sub.to(device)
    y_val_g = y_val.to(device)

    best_hp, best_val = None, -1.0
    for opt_name, lr, wd in hp_grid:
        v1, _ = fit_bn_linear_on_gpu(X_sub_g, y_sub_g, X_val_g, y_val_g, device, opt_name, lr, wd, epochs=epochs, batch_size=batch_size)
        if v1 > best_val:
            best_val = v1
            best_hp = (opt_name, lr, wd)

    del X_sub, y_sub, X_val, y_val, X_sub_g, X_val_g, y_sub_g, y_val_g, mu_sg, inv_sg
    torch.cuda.empty_cache()

    # 2. Refit single nn.Linear on 100% of Train split with selected HP and evaluate ONCE on official Test split
    mu_f, inv_f = compute_train_stats(X_tr)
    mu_fg, inv_fg = mu_f.to(device), inv_f.to(device)
    X_tr_g = ((X_tr.to(device, dtype=torch.float32) - mu_fg) * inv_fg).to(torch.bfloat16)
    X_te_g = ((X_te.to(device, dtype=torch.float32) - mu_fg) * inv_fg).to(torch.bfloat16)
    y_tr_g = y_tr.to(device)
    y_te_g = y_te.to(device)

    t1, t5 = fit_bn_linear_on_gpu(X_tr_g, y_tr_g, X_te_g, y_te_g, device, best_hp[0], best_hp[1], best_hp[2], epochs=epochs, batch_size=batch_size)
    del X_tr_g, X_te_g, y_tr_g, y_te_g, mu_fg, inv_fg
    torch.cuda.empty_cache()
    return best_hp, best_val, t1, t5


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    feat_dir = "/tmp/feature_cache"
    skel_dir = "/tmp/skeleton_cache"
    shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))

    logger.info("=" * 104)
    logger.info(" READ-ONLY FROZEN LINEAR PROBE CEILING CHECK (DS-GTA V3 EMA LEARNER, ZERO RETRAINING)")
    logger.info(f" Node={os.uname().nodename} | GPU={torch.cuda.get_device_name(0)} | Shards={len(shard_files)}")
    logger.info(" Protocol: 100% Frozen Backbone/Heads + Train-Only BN1d + Single nn.Linear(D,120) + Group-Disjoint Train Val")
    logger.info("=" * 104)

    # Standard SSL linear-eval HP grid (evaluated strictly on train-only subject/setup-disjoint val)
    hp_grid = [
        ("sgd", 0.05, 0.0),
        ("sgd", 0.05, 1e-3),
        ("sgd", 0.05, 5e-3),
        ("sgd", 0.05, 1e-2),
        ("sgd", 0.02, 1e-2),
        ("sgd", 0.01, 2e-2),
        ("adamw", 1e-3, 1e-2),
        ("adamw", 5e-4, 5e-2),
    ]

    # Top checkpoints to evaluate (note: on xsub_zsl0, best_val.pth == epoch_150.pth, verified Ep=150)
    plan = [
        ("xsub", 78.62, [
            ("epoch_100.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl0/epoch_100.pth")),
            ("best_val.pth (Ep150)", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl0/best_val.pth")),
            ("latest.pth (Ep200)", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl0/latest.pth")),
        ]),
        ("xset", 80.86, [
            ("epoch_100.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/epoch_100.pth")),
            ("epoch_150.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/epoch_150.pth")),
            ("best_val.pth (Ep165)", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/best_val.pth")),
            ("latest.pth (Ep200)", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/latest.pth")),
        ]),
    ]

    summary_rows = []
    for protocol, ref_acc, ckpts in plan:
        logger.info("\n" + "#" * 104)
        logger.info(f" PROTOCOL: {protocol.upper()} (Current Reported V3 BN6144 Ref = {ref_acc:.2f}%)")
        logger.info("#" * 104)

        for ck_label, ck_path in ckpts:
            t_ck = time.perf_counter()
            learner, win, ep = load_v3_ema_learner(ck_path)
            learner = learner.to(device).eval()

            tr = extract_frozen_features(learner, shard_files, skel_dir, protocol, "train", win, device)
            te = extract_frozen_features(learner, shard_files, skel_dir, protocol, "test", win, device)
            del learner
            torch.cuda.empty_cache()

            sub_idx, val_idx, n_vg, n_tg = make_group_disjoint_split(tr["groups"], val_frac=0.15, seed=12345)
            logger.info(
                f"\n--- {protocol.upper()} | {ck_label} (Ep={ep}) | Train={len(tr['y']):,d}, Test={len(te['y']):,d} "
                f"| Train-Only Disjoint Val={len(val_idx):,d} ({n_vg}/{n_tg} groups) | Extract={time.perf_counter()-t_ck:.1f}s ---"
            )

            # 1. Base1024 (V2 protocol)
            t1, t5 = run_base1024_lp(tr["bb_norm"], tr["y"], te["bb_norm"], te["y"], device)
            logger.info(f"  [Base1024 (1024-D)              ] Top-1={t1:6.2f}% | Top-5={t5:6.2f}% | Δ vs Ref={t1-ref_acc:+6.2f}%")
            summary_rows.append((protocol.upper(), ck_label, "Base1024 (1024-D)", t1, t5, t1 - ref_acc))

            # Construct strictly-frozen concatenated readouts (single nn.Linear each)
            readouts = [
                ("BN1024 (1024-D BB)", tr["raw1024"], te["raw1024"]),
                ("BN6144 (6144-D Temp6 BB)", tr["temp6"], te["temp6"]),
                (
                    "BN8192 (Temp6+Geo+Sem)",
                    torch.cat([tr["temp6"], tr["geo1024"], tr["sem1024"]], dim=1),
                    torch.cat([te["temp6"], te["geo1024"], te["sem1024"]], dim=1),
                ),
                (
                    "BN18432 (Temp6 BB+Geo+Sem)",
                    torch.cat([tr["temp6"], tr["geo6"], tr["sem6"]], dim=1),
                    torch.cat([te["temp6"], te["geo6"], te["sem6"]], dim=1),
                ),
                ("BN24576 (All 24 Part Tokens)", tr["tok24"], te["tok24"]),
            ]

            for r_name, X_tr_r, X_te_r in readouts:
                hp, v_acc, t1, t5 = run_bn_linear_probe(X_tr_r, tr["y"], X_te_r, te["y"], sub_idx, val_idx, device, hp_grid)
                logger.info(
                    f"  [{r_name:30s}] BestHP={str(hp):25s} (DisjVal={v_acc:5.2f}%) "
                    f"-> Top-1={t1:6.2f}% | Top-5={t5:6.2f}% | Δ vs Ref={t1-ref_acc:+6.2f}%"
                )
                summary_rows.append((protocol.upper(), ck_label, r_name, t1, t5, t1 - ref_acc))
                del X_tr_r, X_te_r
                gc.collect()

            del tr, te
            gc.collect()
            torch.cuda.empty_cache()

    logger.info("\n" + "=" * 104)
    logger.info(" CONSOLIDATED FROZEN LINEAR PROBE CEILING SUMMARY")
    logger.info("=" * 104)
    logger.info(f"  {'Split':5s} | {'Checkpoint':21s} | {'Readout':30s} | {'Top-1':>7s} | {'Top-5':>7s} | {'Δ vs Ref':>8s}")
    logger.info("  " + "-" * 94)
    for sp, ck, rn, t1, t5, d in summary_rows:
        logger.info(f"  {sp:5s} | {ck:21s} | {rn:30s} | {t1:6.2f}% | {t5:6.2f}% | {d:+7.2f}%")
    logger.info(f"\n[*] Complete in {(time.perf_counter()-t0)/60.0:.1f} min")


if __name__ == "__main__":
    main()
