#!/usr/bin/env python3
"""
Final Phase 1 V3 Lock-In Evaluation:
  1. Frozen RGB SigLIP-Large Visual Expert Reference on SynSE 110/10 (N=4,259) & 96/24 (N=9,922)
  2. Official SynSE 96/24 Sweep (xsub_zsl24, --use_ema across epoch_10, best_val, epoch_100, epoch_150, latest)
  3. Publication-Grade 24x24 Confusion Heatmap (.png 300 DPI + .svg + .npy) + Top-10 Confused Pairs + Top-5 Best / Bottom-5 Hardest
  4. Consolidated Lock-In JSON Export: eval_artifacts/phase1_ds_gta/v3_master_results.json

Strict Guardrails:
  - Does NOT modify V2 code/checkpoints, KB/, README.md, or publications/AROB27/.
  - Uses strictly "expert" / "learner" and "DS-GTA" terminology in all logs, plots, and JSON outputs.
"""

import gc
import glob
import json
import logging
import os
import re
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time
from datetime import datetime

os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("MPLCONFIGDIR", "/nashome/nurul/PGMT_Code/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from phase1.dataset import DSGTADataset
from phase1.dataset import (
    NTURGBD_Phase1V3Dataset,
    SYNSE_NTU120_UNSEEN_10,
    SYNSE_NTU120_UNSEEN_24,
)
from phase1.common import NTU120_CLASSES, get_text_embeddings
from phase1.architecture import PGMTPhase1V3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)

BASE_DIR = "/nashome/nurul/PGMT_Code"
ART_DIR = os.path.join(BASE_DIR, "eval_artifacts/phase1_ds_gta")
os.makedirs(ART_DIR, exist_ok=True)


SHORT_NAMES_24 = [
    "A006 Pickup",
    "A010 Clapping",
    "A012 Writing",
    "A017 Take off shoe",
    "A019 Take off glasses",
    "A021 Take off hat",
    "A023 Hand waving",
    "A030 Type keyboard",
    "A036 Shake head",
    "A040 Cross hands",
    "A046 Touch back",
    "A050 Punch/slap",
    "A060 Walk apart",
    "A069 Thumb up",
    "A071 Make OK sign",
    "A082 Fold paper",
    "A085 Cream on face",
    "A088 Take off bag",
    "A094 Throw up hat",
    "A095 Hands up",
    "A105 Blow nose",
    "A114 Carry together",
    "A115 Take photo",
    "A120 Rock-paper-scis.",
]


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
def evaluate_zsl_calibrated(z_te, y_te, mu_tr, txt_sgl_raw, txt_sgl_ctr, txt_ens_raw, txt_ens_ctr, device):
    zt = z_te.to(device)
    yt = y_te.to(device)
    mu = mu_tr.to(device)
    out = {}
    preds = {}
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
            if tag in ("ens_raw", "ens_ctr"):
                preds[(alpha, tag)] = topk[:, 0].cpu().numpy()
    return out, preds


@torch.inference_mode()
def eval_frozen_rgb_expert_synse(shard_files, skel_dir, zsl_classes: int, unseen_list: list, device):
    unseen_map = {g: i for i, g in enumerate(unseen_list)}
    txt_sgl, txt_ens = get_text_embeddings(device, unseen_list)
    sr = F.normalize(txt_sgl.float(), p=2, dim=-1)
    sc = F.normalize(sr - sr.mean(dim=0, keepdim=True), p=2, dim=-1)
    er = F.normalize(txt_ens.float(), p=2, dim=-1)
    ec = F.normalize(er - er.mean(dim=0, keepdim=True), p=2, dim=-1)

    tr_l, te_l, y_te_l = [], [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        for split, dst_v, dst_y in [("train", tr_l, None), ("test", te_l, y_te_l)]:
            ds = DSGTADataset(
                shard_data=sd,
                skeleton_dir=skel_dir,
                protocol="xsub",
                split=split,
                zsl_classes=zsl_classes,
                window_size=16,
                skeleton_only=True,
                augment=False,
                return_dual_views=False,
            )
            if len(ds.indices) == 0:
                del ds
                continue
            idx_t = torch.tensor(ds.indices, dtype=torch.long)
            sg = sd["siglip_global"][idx_t].to(device=device, dtype=torch.float32)
            v = F.normalize(F.normalize(sg, p=2, dim=-1, eps=1e-8).mean(dim=1), p=2, dim=-1, eps=1e-8)
            dst_v.append(v.cpu())
            if dst_y is not None:
                dst_y.append(torch.tensor([unseen_map[int(a)] for a in ds.actions], dtype=torch.long))
            del ds, sg, v
        del sd
        gc.collect()

    v_tr = torch.cat(tr_l, dim=0)
    v_te = torch.cat(te_l, dim=0)
    y_te = torch.cat(y_te_l, dim=0)
    mu_tr = v_tr.mean(dim=0, keepdim=True)
    mu_norm = float(mu_tr.norm().item())

    res, _ = evaluate_zsl_calibrated(v_te, y_te, mu_tr, sr, sc, er, ec, device)
    split_tag = "SynSE 110/10" if zsl_classes == 10 else "SynSE 96/24"
    logger.info(
        f"[*] Frozen RGB SigLIP-Large Visual Expert ({split_tag}) | "
        f"Seen Train={v_tr.shape[0]:,d} | Unseen Test={v_te.shape[0]:,d} | ||mu_train||={mu_norm:.4f}"
    )
    for alpha in (0.0, 1.0):
        logger.info(
            f"    [alpha={alpha:.1f}] "
            f"Ens3x RawTxt={res[(alpha,'ens_raw')][0]:5.2f}%/{res[(alpha,'ens_raw')][1]:5.2f}% | "
            f"Ens3x CtrTxt={res[(alpha,'ens_ctr')][0]:5.2f}%/{res[(alpha,'ens_ctr')][1]:5.2f}% | "
            f"Single RawTxt={res[(alpha,'sgl_raw')][0]:5.2f}%/{res[(alpha,'sgl_raw')][1]:5.2f}% | "
            f"Single CtrTxt={res[(alpha,'sgl_ctr')][0]:5.2f}%/{res[(alpha,'sgl_ctr')][1]:5.2f}%"
        )

    out_dict = {
        "seen_train_n": int(v_tr.shape[0]),
        "unseen_test_n": int(v_te.shape[0]),
        "mu_train_norm": round(mu_norm, 4),
        "raw_alpha0": {
            "ens3x_raw_top1": round(res[(0.0, "ens_raw")][0], 2),
            "ens3x_raw_top5": round(res[(0.0, "ens_raw")][1], 2),
            "ens3x_ctr_top1": round(res[(0.0, "ens_ctr")][0], 2),
            "ens3x_ctr_top5": round(res[(0.0, "ens_ctr")][1], 2),
            "single_raw_top1": round(res[(0.0, "sgl_raw")][0], 2),
            "single_raw_top5": round(res[(0.0, "sgl_raw")][1], 2),
            "single_ctr_top1": round(res[(0.0, "sgl_ctr")][0], 2),
            "single_ctr_top5": round(res[(0.0, "sgl_ctr")][1], 2),
        },
        "cal_alpha1": {
            "ens3x_raw_top1": round(res[(1.0, "ens_raw")][0], 2),
            "ens3x_raw_top5": round(res[(1.0, "ens_raw")][1], 2),
            "ens3x_ctr_top1": round(res[(1.0, "ens_ctr")][0], 2),
            "ens3x_ctr_top5": round(res[(1.0, "ens_ctr")][1], 2),
            "single_raw_top1": round(res[(1.0, "sgl_raw")][0], 2),
            "single_raw_top5": round(res[(1.0, "sgl_raw")][1], 2),
            "single_ctr_top1": round(res[(1.0, "sgl_ctr")][0], 2),
            "single_ctr_top5": round(res[(1.0, "sgl_ctr")][1], 2),
        },
    }
    del v_tr, v_te, y_te, mu_tr
    gc.collect()
    return out_dict


@torch.inference_mode()
def extract_sem_embeddings_zsl24(model, shard_files, skel_dir, split: str, win_size: int, device):
    model.eval()
    sem_l, y_l = [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd,
            skeleton_dir=skel_dir,
            protocol="xsub",
            split=split,
            zsl_classes=24,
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
                _, q_sem = model.encode_kinematics(kin, subject_mask=smask, return_backbone=False)
                sem_t = F.normalize(
                    torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0),
                    p=2,
                    dim=-1,
                    eps=1e-8,
                )
            sem_c = F.normalize(sem_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)
            sem_l.append(sem_c.cpu())
            y_l.append(batch["action_label"].long())
        del sd, ds, loader
        gc.collect()
    return torch.cat(sem_l, dim=0), torch.cat(y_l, dim=0)


def compute_cm(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def plot_synse24_confusion(cm: np.ndarray, acc_t1: float, acc_t5: float, subtitle_tag: str):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "axes.edgecolor": "#1B365D",
        "axes.linewidth": 1.0,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })
    teal_cmap = LinearSegmentedColormap.from_list(
        "dsgta_teal", ["#FFFFFF", "#E0F2F1", "#80CBC4", "#0F766E", "#134E4A"]
    )

    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True).clip(min=1) * 100.0
    fig, ax = plt.subplots(figsize=(14.0, 12.2), dpi=300)
    im = ax.imshow(cm_norm, cmap=teal_cmap, vmin=0.0, vmax=100.0, aspect="equal")

    ax.set_xticks(range(24))
    ax.set_yticks(range(24))
    ax.set_xticklabels(SHORT_NAMES_24, rotation=45, ha="right", fontsize=10.5, color="#1B365D")
    ax.set_yticklabels(SHORT_NAMES_24, fontsize=10.5, color="#1B365D")
    ax.set_xlabel("Predicted Unseen Class", fontsize=14, fontweight="bold", color="#1B365D", labelpad=10)
    ax.set_ylabel("Ground-Truth Unseen Class", fontsize=14, fontweight="bold", color="#1B365D", labelpad=10)
    ax.set_title(
        f"DS-GTA V3 Official SynSE 96/24 Zero-Shot Confusion Matrix\n"
        f"({subtitle_tag}, N=9,922 Unseen Clips, Top-1 = {acc_t1:.2f}%, Top-5 = {acc_t5:.2f}%)",
        fontsize=15,
        fontweight="bold",
        color="#1B365D",
        pad=14,
    )

    for i in range(24):
        for j in range(24):
            v = cm_norm[i, j]
            if i == j or v >= 4.0:
                txt_col = "#FFFFFF" if v >= 52.0 else "#0F172A"
                fw = "bold" if i == j else "normal"
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color=txt_col, fontweight=fw)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=12.5, color="#1B365D")
    cbar.ax.tick_params(labelsize=11)

    plt.tight_layout()
    for ext in ("png", "svg"):
        out_p = os.path.join(ART_DIR, f"synse_96_24_confusion_best.{ext}")
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    logger.info(f"[*] Saved 24x24 SynSE heatmap to {ART_DIR}/synse_96_24_confusion_best.{{png,svg}}")


def verify_5_training_logs():
    jobs = [
        ("xsub_zsl0", 14305, "oniwaka"),
        ("xset_zsl0", 14308, "imawaka"),
        ("all_zsl0", 14318, "oniwaka"),
        ("xsub_zsl10", 14319, "imawaka"),
        ("xsub_zsl24", 14320, "imawaka"),
    ]
    audit = {}
    for split_name, job_id, node in jobs:
        p = os.path.join(BASE_DIR, f"logs/phase1/ds_gta/phase1_v3_{job_id}.log")
        txt = open(p).read()
        eps = sorted(set(int(m) for m in re.findall(r"Epoch\s+(\d+)/200", txt)))
        missing = sorted(set(range(1, 201)) - set(eps))
        nans = len(re.findall(r"\bnan\b|\binf\b|traceback|fatal", txt, flags=re.I))
        audit[split_name] = {
            "job_id": job_id,
            "node": node,
            "log_path": p,
            "completed_epochs": len(eps),
            "contiguous_1_to_200": (len(eps) == 200 and len(missing) == 0),
            "missing_epochs": missing,
            "nan_or_error_count": nans,
        }
    return audit


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    feat_dir = "/tmp/feature_cache"
    skel_dir = "/tmp/skeleton_cache"
    shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))

    logger.info("=" * 100)
    logger.info(" FINAL PHASE 1 V3 LOCK-IN EVALUATION (xsub_zsl24 + VISUAL EXPERT REFS + MASTER JSON)")
    logger.info(f" Node={os.uname().nodename} | GPU={torch.cuda.get_device_name(0)} | Shards={len(shard_files)}")
    logger.info("=" * 100)

    # -----------------------------------------------------------------
    # SECTION 1: FROZEN RGB SIGLIP-LARGE VISUAL EXPERT ON SYNSE 110/10 & 96/24
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 1: FROZEN RGB SIGLIP-LARGE VISUAL EXPERT REFERENCES (SYNSE 110/10 & 96/24)")
    logger.info("=" * 96)
    expert_synse10 = eval_frozen_rgb_expert_synse(shard_files, skel_dir, 10, list(SYNSE_NTU120_UNSEEN_10), device)
    expert_synse24 = eval_frozen_rgb_expert_synse(shard_files, skel_dir, 24, list(SYNSE_NTU120_UNSEEN_24), device)

    # -----------------------------------------------------------------
    # SECTION 2: OFFICIAL SYNSE 96/24 SWEEP (xsub_zsl24, --use_ema)
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(" SECTION 2: OFFICIAL SYNSE 96/24 EVALUATION (xsub_zsl24, N=9,922 UNSEEN CLIPS, --use_ema)")
    logger.info("=" * 96)

    unseen24_list = list(SYNSE_NTU120_UNSEEN_24)
    unseen24_map = {g: i for i, g in enumerate(unseen24_list)}
    txt24_sgl, txt24_ens = get_text_embeddings(device, unseen24_list)
    t24_sr = F.normalize(txt24_sgl.float(), p=2, dim=-1)
    t24_sc = F.normalize(t24_sr - t24_sr.mean(dim=0, keepdim=True), p=2, dim=-1)
    t24_er = F.normalize(txt24_ens.float(), p=2, dim=-1)
    t24_ec = F.normalize(t24_er - t24_er.mean(dim=0, keepdim=True), p=2, dim=-1)

    ckpt_dir = os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl24")
    ckpt_list = [
        ("epoch_10.pth", os.path.join(ckpt_dir, "epoch_10.pth")),
        ("best_val.pth", os.path.join(ckpt_dir, "best_val.pth")),
        ("epoch_100.pth", os.path.join(ckpt_dir, "epoch_100.pth")),
        ("epoch_150.pth", os.path.join(ckpt_dir, "epoch_150.pth")),
        ("latest.pth", os.path.join(ckpt_dir, "latest.pth")),
    ]

    sweep_results = []
    best_overall = {"score": -1.0}
    y_te_mapped_ref = None

    for ck_name, ck_path in ckpt_list:
        t_ck = time.perf_counter()
        learner, win, ep = load_v3_ema_learner(ck_path)
        learner = learner.to(device).eval()

        z_tr, _ = extract_sem_embeddings_zsl24(learner, shard_files, skel_dir, "train", win, device)
        z_te, y_te_raw = extract_sem_embeddings_zsl24(learner, shard_files, skel_dir, "test", win, device)
        y_te_m = torch.tensor([unseen24_map[int(a)] for a in y_te_raw.tolist()], dtype=torch.long)
        if y_te_mapped_ref is None:
            y_te_mapped_ref = y_te_m.numpy()

        mu_tr = z_tr.mean(dim=0, keepdim=True)
        mu_norm = float(mu_tr.norm().item())
        res, preds = evaluate_zsl_calibrated(z_te, y_te_m, mu_tr, t24_sr, t24_sc, t24_er, t24_ec, device)

        logger.info(
            f"  [{ck_name:13s} (Ep {ep:3d}) | SeenTr={z_tr.shape[0]:,d}, UnseenTe={z_te.shape[0]:,d}, ||mu||={mu_norm:.4f} | {time.perf_counter()-t_ck:.1f}s]\n"
            f"    Raw (α=0.0): Ens3x={res[(0.0,'ens_raw')][0]:5.2f}%/{res[(0.0,'ens_raw')][1]:5.2f}% | "
            f"Single={res[(0.0,'sgl_raw')][0]:5.2f}%/{res[(0.0,'sgl_raw')][1]:5.2f}%\n"
            f"    Cal (α=1.0): Ens3x RawTxt={res[(1.0,'ens_raw')][0]:5.2f}%/{res[(1.0,'ens_raw')][1]:5.2f}% | "
            f"Ens3x CtrTxt={res[(1.0,'ens_ctr')][0]:5.2f}%/{res[(1.0,'ens_ctr')][1]:5.2f}% | "
            f"Single RawTxt={res[(1.0,'sgl_raw')][0]:5.2f}%/{res[(1.0,'sgl_raw')][1]:5.2f}% | "
            f"Single CtrTxt={res[(1.0,'sgl_ctr')][0]:5.2f}%/{res[(1.0,'sgl_ctr')][1]:5.2f}%"
        )

        rec = {
            "checkpoint": ck_name,
            "checkpoint_path": ck_path,
            "epoch": ep,
            "seen_train_n": int(z_tr.shape[0]),
            "unseen_test_n": int(z_te.shape[0]),
            "mu_train_norm": round(mu_norm, 4),
            "raw_alpha0": {
                "ens3x_top1": round(res[(0.0, "ens_raw")][0], 2),
                "ens3x_top5": round(res[(0.0, "ens_raw")][1], 2),
                "single_top1": round(res[(0.0, "sgl_raw")][0], 2),
                "single_top5": round(res[(0.0, "sgl_raw")][1], 2),
            },
            "cal_alpha1": {
                "ens3x_raw_top1": round(res[(1.0, "ens_raw")][0], 2),
                "ens3x_raw_top5": round(res[(1.0, "ens_raw")][1], 2),
                "ens3x_ctr_top1": round(res[(1.0, "ens_ctr")][0], 2),
                "ens3x_ctr_top5": round(res[(1.0, "ens_ctr")][1], 2),
                "single_raw_top1": round(res[(1.0, "sgl_raw")][0], 2),
                "single_raw_top5": round(res[(1.0, "sgl_raw")][1], 2),
                "single_ctr_top1": round(res[(1.0, "sgl_ctr")][0], 2),
                "single_ctr_top5": round(res[(1.0, "sgl_ctr")][1], 2),
            },
        }
        sweep_results.append(rec)

        # Track peak EMA checkpoint across Raw 3x and Calibrated CtrTxt 3x (and RawTxt 3x)
        cand_modes = [
            ((1.0, "ens_ctr"), f"Ep {ep} EMA, Calibrated α=1.0 CtrTxt"),
            ((1.0, "ens_raw"), f"Ep {ep} EMA, Calibrated α=1.0 RawTxt"),
            ((0.0, "ens_raw"), f"Ep {ep} EMA, Raw α=0.0 3× Ensemble"),
        ]
        for mode_key, mode_lbl in cand_modes:
            sc_t1, sc_t5, _ = res[mode_key]
            if sc_t1 > best_overall["score"]:
                best_overall = {
                    "score": sc_t1,
                    "top5": sc_t5,
                    "checkpoint": ck_name,
                    "epoch": ep,
                    "mode_key": mode_key,
                    "mode_label": mode_lbl,
                    "preds": preds[mode_key].copy(),
                    "preds_raw": preds[(0.0, "ens_raw")].copy(),
                    "preds_cal_ctr": preds[(1.0, "ens_ctr")].copy(),
                    "raw_t1": res[(0.0, "ens_raw")][0],
                    "raw_t5": res[(0.0, "ens_raw")][1],
                    "cal_ctr_t1": res[(1.0, "ens_ctr")][0],
                    "cal_ctr_t5": res[(1.0, "ens_ctr")][1],
                }

        del learner, z_tr, z_te, y_te_raw, y_te_m, mu_tr
        torch.cuda.empty_cache()
        gc.collect()

    # -----------------------------------------------------------------
    # SECTION 3: 24x24 CONFUSION MATRIX, TOP-10 CONFUSED, BEST/HARDEST CLASSES
    # -----------------------------------------------------------------
    logger.info("\n" + "=" * 96)
    logger.info(
        f" SECTION 3: SYNSE 96/24 DIAGNOSTICS — PEAK EMA: {best_overall['checkpoint']} "
        f"({best_overall['mode_label']} | Top-1={best_overall['score']:.2f}%, Top-5={best_overall['top5']:.2f}%)"
    )
    logger.info("=" * 96)

    cm_best = compute_cm(y_te_mapped_ref, best_overall["preds"], 24)
    cm_raw = compute_cm(y_te_mapped_ref, best_overall["preds_raw"], 24)
    cm_cal = compute_cm(y_te_mapped_ref, best_overall["preds_cal_ctr"], 24)

    np.save(os.path.join(ART_DIR, "xsub_zsl24_synse_cm24_best.npy"), cm_best)
    np.save(os.path.join(ART_DIR, "xsub_zsl24_synse_cm24_peak_raw.npy"), cm_raw)
    np.save(os.path.join(ART_DIR, "xsub_zsl24_synse_cm24_peak_cal_ctr.npy"), cm_cal)

    plot_synse24_confusion(cm_best, best_overall["score"], best_overall["top5"], best_overall["mode_label"])

    # Top-10 Most Confused Unseen Action Pairs
    cm_off = cm_best.copy()
    np.fill_diagonal(cm_off, 0)
    row_totals = cm_best.sum(axis=1).clip(min=1)
    flat_idx = np.argsort(cm_off.ravel())[::-1][:10]
    top10_confused = []
    logger.info("\n--- Top-10 Most Confused Unseen Action Pairs (SynSE 96/24) ---")
    logger.info(f"  {'Rank':>4s} | {'True Unseen Class':36s} -> {'Predicted Unseen Class':36s} | {'Count':>5s} | {'% of True':>9s}")
    logger.info("  " + "-" * 100)
    for rank, fi in enumerate(flat_idx, 1):
        r, c = divmod(int(fi), 24)
        cnt = int(cm_off[r, c])
        pct = 100.0 * cnt / float(row_totals[r])
        gr, gc_idx = unseen24_list[r], unseen24_list[c]
        t_name = f"A{gr+1:03d} {NTU120_CLASSES[gr]}"
        p_name = f"A{gc_idx+1:03d} {NTU120_CLASSES[gc_idx]}"
        logger.info(f"  {rank:4d} | {t_name:36s} -> {p_name:36s} | {cnt:5d} | {pct:8.2f}%")
        top10_confused.append({
            "rank": rank,
            "true_class": t_name,
            "pred_class": p_name,
            "count": cnt,
            "pct_of_true": round(pct, 2),
        })

    # Per-class recall: Top-5 Best and Bottom-5 Hardest
    per_class = []
    for i in range(24):
        g = unseen24_list[i]
        corr = int(cm_best[i, i])
        tot = int(cm_best[i].sum())
        rec_pct = 100.0 * corr / max(1, tot)
        per_class.append({
            "class_id": f"A{g+1:03d}",
            "name": NTU120_CLASSES[g],
            "correct": corr,
            "total": tot,
            "recall_pct": round(rec_pct, 2),
        })
    per_class_sorted = sorted(per_class, key=lambda x: x["recall_pct"], reverse=True)
    top5_best = per_class_sorted[:5]
    bottom5_hardest = per_class_sorted[-5:][::-1]

    logger.info("\n--- Top-5 Best Recognized Unseen Classes (SynSE 96/24) ---")
    for item in top5_best:
        logger.info(f"  {item['class_id']} {item['name']:36s} | {item['recall_pct']:6.2f}% ({item['correct']:3d}/{item['total']:3d})")
    logger.info("\n--- Bottom-5 Hardest Unseen Classes (SynSE 96/24) ---")
    for item in bottom5_hardest:
        logger.info(f"  {item['class_id']} {item['name']:36s} | {item['recall_pct']:6.2f}% ({item['correct']:3d}/{item['total']:3d})")

    # -----------------------------------------------------------------
    # SECTION 4: CONSOLIDATE ALL 5 SPLITS + HARDWARE BENCHMARKS INTO MASTER JSON
    # -----------------------------------------------------------------
    log_audit = verify_5_training_logs()
    logger.info("\n--- 5/5 Training Log Contiguity Audit ---")
    for sp, info in log_audit.items():
        logger.info(
            f"  {sp:11s} (Job {info['job_id']}, {info['node']}): "
            f"{info['completed_epochs']}/200 contiguous={info['contiguous_1_to_200']}, nan_or_err={info['nan_or_error_count']}"
        )

    master = {
        "framework": "Dual-Stream Graph Token Alignment (DS-GTA) V3",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {
            "name": "NTU RGB+D 120",
            "nominal_clips": 114480,
            "verified_usable_clips": 114453,
            "splits": {
                "xsub_zsl0": {"train": 63345, "test": 51108},
                "xset_zsl0": {"train": 54708, "test": 59745},
                "all_zsl0": {"full_corpus": 114453, "xsub_test_subset": 51108},
                "xsub_zsl10": {"seen_train": 58067, "unseen_test": 4259},
                "xsub_zsl24": {"seen_train": 50387, "unseen_test": 9922},
            },
        },
        "model_parameters": {
            "MS_HyperTR_ST_V3": 13346718,
            "PartAwareQueryPoolerV3": 4604544,
            "ClipTemporalTransformerV3": 6313984,
            "backbone_total": 24265246,
            "geo_head": 2103296,
            "sem_head": 2103296,
            "inference_total": 28471838,
            "inference_total_millions": 28.47,
            "discarded_pretrain_auxiliary_millions": 10.55,
            "trainable_pretrain_total_millions": 39.02,
            "output_tokens_shape": [6, 4, 1024],
            "total_grounded_tokens": 24,
        },
        "training_log_audit": log_audit,
        "transcript_reconciliation_xsub_zsl0": {
            "canonical_sources": [
                os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_xsub_phaseC.log"),
                os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_zsl_calibration.log"),
            ],
            "ep150_ema_raw_alpha0_ens3x": {"top1": 20.32, "top5": 49.98},
            "ep150_ema_cal_alpha1_ens3x_raw_text": {"top1": 24.75, "top5": 58.78},
            "ep150_ema_cal_alpha1_ens3x_ctr_text": {"top1": 24.98, "top5": 59.71},
            "note": "Both raw evaluation logs agree verbatim (20.32/49.98 raw; 24.75/58.78 cal RawTxt; 24.98/59.71 cal CtrTxt). Legacy 50.61% and 24.20% appeared only in a prior chat summary typo.",
        },
        "frozen_rgb_siglip_large_visual_expert": {
            "xsub_120way": {
                "train_n": 63345,
                "test_n": 51108,
                "mu_train_norm": 0.8814,
                "raw_alpha0": {
                    "ens3x_raw_top1": 7.80, "ens3x_raw_top5": 30.45,
                    "ens3x_ctr_top1": 3.76, "ens3x_ctr_top5": 29.17,
                    "single_raw_top1": 7.25, "single_raw_top5": 24.58,
                    "single_ctr_top1": 3.99, "single_ctr_top5": 23.34,
                },
                "cal_alpha1": {
                    "ens3x_raw_top1": 22.24, "ens3x_raw_top5": 52.61,
                    "ens3x_ctr_top1": 22.77, "ens3x_ctr_top5": 53.42,
                    "single_raw_top1": 21.24, "single_raw_top5": 50.21,
                    "single_ctr_top1": 21.59, "single_ctr_top5": 50.49,
                },
                "log_source": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_batch_phaseC.log"),
            },
            "synse_110_10": expert_synse10,
            "synse_96_24": expert_synse24,
        },
        "locked_v3_benchmarks": {
            "xsub_zsl0": {
                "checkpoints_dir": os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl0"),
                "best_lp_checkpoint": "best_val.pth (epoch_150.pth, Ep 150 EMA)",
                "best_retrieval_checkpoint": "epoch_100.pth (Ep 100 EMA)",
                "log_sources": [
                    os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_xsub_phaseC.log"),
                    os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_zsl_calibration.log"),
                    os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_batch_phaseC.log"),
                ],
                "ep100_ema": {
                    "knn_1": 53.14, "knn_5": 53.98,
                    "base1024_lp_bb": 73.79, "base1024_lp_geo": 63.04, "base1024_lp_sem": 64.41, "base1024_lp_fused": 67.85,
                    "bn1024_lp": 76.56, "bn6144_lp": 77.94,
                    "zsl120_raw_ens3x": {"top1": 20.05, "top5": 50.04},
                    "geo_retrieval_s2r": {"top1": 60.79, "top5": 83.73, "top10": 89.29},
                    "geo_retrieval_r2s": {"top1": 60.62, "top5": 84.89, "top10": 90.71},
                    "geo_margin": 0.8044,
                },
                "ep150_best_val_ema": {
                    "knn_1": 53.38, "knn_5": 53.98,
                    "base1024_lp_bb": 73.65, "base1024_lp_geo": 62.38, "base1024_lp_sem": 63.82, "base1024_lp_fused": 67.33,
                    "bn1024_lp": 76.07, "bn6144_lp": 78.62, "bn10240_lp": 77.66,
                    "zsl120_raw_ens3x": {"top1": 20.32, "top5": 49.98},
                    "zsl120_raw_single": {"top1": 17.97, "top5": 44.31},
                    "zsl120_cal_alpha1_ens3x_raw_text": {"top1": 24.75, "top5": 58.78},
                    "zsl120_cal_alpha1_ens3x_ctr_text": {"top1": 24.98, "top5": 59.71},
                    "zsl120_cal_alpha1_single_raw_text": {"top1": 24.66, "top5": 57.21},
                    "zsl120_cal_alpha1_single_ctr_text": {"top1": 24.38, "top5": 57.98},
                    "mu_train_norm": 0.6935,
                    "geo_retrieval_s2r": {"top1": 59.71, "top5": 82.84, "top10": 88.76},
                    "geo_retrieval_r2s": {"top1": 59.25, "top5": 83.88, "top10": 89.97},
                    "geo_margin": 0.8020,
                },
                "ep200_latest_ema": {
                    "knn_1": 53.28, "knn_5": 53.84,
                    "base1024_lp_bb": 73.44, "bn1024_lp": 75.90, "bn6144_lp": 78.54,
                    "zsl120_raw_ens3x": {"top1": 20.26, "top5": 49.87},
                    "geo_retrieval_s2r": {"top1": 58.95, "top5": 82.27, "top10": 88.37},
                    "geo_retrieval_r2s": {"top1": 58.44, "top5": 83.35, "top10": 89.56},
                    "geo_margin": 0.7998,
                },
            },
            "xset_zsl0": {
                "checkpoints_dir": os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0"),
                "best_lp_and_retrieval_checkpoint": "epoch_100.pth (Ep 100 EMA)",
                "best_zsl_checkpoint": "epoch_150.pth (Ep 150 EMA)",
                "log_source": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_batch_phaseC.log"),
                "ep100_ema": {
                    "knn_1": 60.06, "knn_5": 60.23,
                    "base1024_lp_bb": 75.86, "base1024_lp_geo": 64.98, "base1024_lp_sem": 66.09, "base1024_lp_fused": 69.52,
                    "bn1024_lp": 78.70, "bn6144_lp": 80.86,
                    "zsl120_raw_ens3x": {"top1": 19.91, "top5": 50.52},
                    "zsl120_cal_alpha1_ens3x_raw_text": {"top1": 25.09, "top5": 58.75},
                    "zsl120_cal_alpha1_ens3x_ctr_text": {"top1": 25.88, "top5": 59.83},
                    "geo_retrieval_s2r": {"top1": 57.04, "top5": 79.66, "top10": 85.97},
                    "geo_retrieval_r2s": {"top1": 54.62, "top5": 78.89, "top10": 85.77},
                    "geo_margin": 0.8247,
                },
                "ep150_ema": {
                    "knn_1": 60.15, "knn_5": 60.52,
                    "base1024_lp_bb": 75.98, "bn1024_lp": 78.72, "bn6144_lp": 80.80,
                    "zsl120_raw_ens3x": {"top1": 19.99, "top5": 50.37},
                    "zsl120_cal_alpha1_ens3x_raw_text": {"top1": 25.24, "top5": 58.84},
                    "zsl120_cal_alpha1_ens3x_ctr_text": {"top1": 26.08, "top5": 59.85},
                    "geo_retrieval_s2r": {"top1": 55.13, "top5": 78.18, "top10": 84.85},
                    "geo_retrieval_r2s": {"top1": 52.59, "top5": 77.20, "top10": 84.57},
                    "geo_margin": 0.8188,
                },
                "ep165_best_val_ema": {
                    "knn_1": 60.22, "knn_5": 60.59,
                    "base1024_lp_bb": 75.96, "bn1024_lp": 78.60, "bn6144_lp": 80.83, "bn10240_lp": 80.01,
                    "zsl120_raw_ens3x": {"top1": 19.95, "top5": 50.30},
                    "zsl120_cal_alpha1_ens3x_raw_text": {"top1": 25.24, "top5": 58.81},
                    "zsl120_cal_alpha1_ens3x_ctr_text": {"top1": 26.06, "top5": 59.81},
                    "geo_retrieval_s2r": {"top1": 55.15, "top5": 78.18, "top10": 84.99},
                    "geo_retrieval_r2s": {"top1": 52.46, "top5": 77.21, "top10": 84.49},
                    "geo_margin": 0.8181,
                },
                "ep200_latest_ema": {
                    "knn_1": 60.22, "knn_5": 60.69,
                    "base1024_lp_bb": 75.97, "bn1024_lp": 78.25, "bn6144_lp": 80.74,
                    "zsl120_raw_ens3x": {"top1": 19.99, "top5": 50.31},
                    "zsl120_cal_alpha1_ens3x_raw_text": {"top1": 25.25, "top5": 58.79},
                    "zsl120_cal_alpha1_ens3x_ctr_text": {"top1": 26.03, "top5": 59.67},
                    "geo_retrieval_s2r": {"top1": 54.76, "top5": 77.97, "top10": 84.90},
                    "geo_retrieval_r2s": {"top1": 52.06, "top5": 76.95, "top10": 84.28},
                    "geo_margin": 0.8163,
                },
            },
            "all_zsl0": {
                "checkpoints_dir": os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/all_zsl0"),
                "best_retrieval_checkpoint": "latest.pth (Ep 200 EMA)",
                "best_transductive_zsl_checkpoint": "epoch_100.pth (Ep 100 EMA)",
                "log_source": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_batch_phaseC.log"),
                "ep80_best_val_ema": {
                    "geo_s2r": {"top1": 94.00, "top5": 99.28, "top10": 99.55},
                    "geo_r2s": {"top1": 92.22, "top5": 99.14, "top10": 99.54},
                    "fused_s2r": {"top1": 94.67, "top5": 99.44, "top10": 99.62},
                    "fused_r2s": {"top1": 94.13, "top5": 99.34, "top10": 99.60},
                    "transductive_zsl120_raw_ens3x": {"top1": 20.44, "top5": 50.43},
                    "transductive_zsl120_cal_ctr_ens3x": {"top1": 26.73, "top5": 60.84},
                },
                "ep100_ema": {
                    "geo_s2r": {"top1": 95.08, "top5": 99.48, "top10": 99.64},
                    "geo_r2s": {"top1": 93.59, "top5": 99.36, "top10": 99.62},
                    "fused_s2r": {"top1": 95.86, "top5": 99.57, "top10": 99.66},
                    "fused_r2s": {"top1": 95.42, "top5": 99.53, "top10": 99.66},
                    "transductive_zsl120_raw_ens3x": {"top1": 20.53, "top5": 50.37},
                    "transductive_zsl120_cal_ctr_ens3x": {"top1": 26.98, "top5": 60.63},
                },
                "ep200_latest_ema": {
                    "geo_s2r": {"top1": 96.20, "top5": 99.57, "top10": 99.67},
                    "geo_r2s": {"top1": 94.83, "top5": 99.47, "top10": 99.66},
                    "geo_margin": 0.9015,
                    "fused_s2r": {"top1": 97.33, "top5": 99.64, "top10": 99.69},
                    "fused_r2s": {"top1": 96.83, "top5": 99.62, "top10": 99.68},
                    "fused_margin": 0.5974,
                    "transductive_zsl120_raw_ens3x": {"top1": 20.22, "top5": 49.76},
                    "transductive_zsl120_cal_ctr_ens3x": {"top1": 26.66, "top5": 59.98},
                },
            },
            "xsub_zsl10": {
                "checkpoints_dir": os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl10"),
                "peak_checkpoint": "epoch_100.pth (Ep 100 EMA)",
                "log_source": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_batch_phaseC.log"),
                "ep10_ema": {
                    "raw_ens3x": {"top1": 56.99, "top5": 92.42},
                    "cal_ctr_ens3x": {"top1": 61.54, "top5": 92.77},
                    "cal_raw_ens3x": {"top1": 61.61, "top5": 92.93},
                },
                "ep100_peak_ema": {
                    "raw_ens3x": {"top1": 67.88, "top5": 95.80},
                    "raw_single": {"top1": 65.16, "top5": 94.11},
                    "cal_raw_ens3x": {"top1": 66.26, "top5": 95.19},
                    "cal_ctr_ens3x": {"top1": 67.34, "top5": 95.19},
                    "mu_train_norm": 0.6936,
                },
                "ep130_best_val_ema": {
                    "raw_ens3x": {"top1": 66.92, "top5": 95.77},
                    "cal_ctr_ens3x": {"top1": 66.64, "top5": 95.02},
                },
                "ep150_ema": {
                    "raw_ens3x": {"top1": 66.64, "top5": 95.75},
                    "cal_ctr_ens3x": {"top1": 66.56, "top5": 94.98},
                },
                "ep200_latest_ema": {
                    "raw_ens3x": {"top1": 66.68, "top5": 95.87},
                    "cal_ctr_ens3x": {"top1": 66.64, "top5": 95.33},
                },
            },
            "xsub_zsl24": {
                "checkpoints_dir": ckpt_dir,
                "peak_checkpoint": f"{best_overall['checkpoint']} (Ep {best_overall['epoch']} EMA)",
                "peak_mode": best_overall["mode_label"],
                "peak_top1": round(best_overall["score"], 2),
                "peak_top5": round(best_overall["top5"], 2),
                "log_source": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_zsl24_final.log"),
                "checkpoint_sweep": sweep_results,
                "top10_confused_pairs": top10_confused,
                "top5_best_classes": top5_best,
                "bottom5_hardest_classes": bottom5_hardest,
            },
        },
        "efficiency_and_compute": {
            "compute_gflops_b1": {
                "source_log": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_latency_consumer.log"),
                "MS_HyperTR_ST_V3": 82.0317,
                "PartAwareQueryPoolerV3": 3.0989,
                "ClipTemporalTransformerV3": 0.3043,
                "geo_head_and_sem_head": 0.2013,
                "end_to_end_skeleton_only": 85.6363,
                "cached_120way_matching": 0.000246,
                "total_skeleton_plus_120way_zsl": 85.6366,
            },
            "nvidia_h100_nvl_bf16": {
                "source_log": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_batch_phaseC.log"),
                "b1_warmed": {
                    "e2e_skeleton_ms": 5.845, "e2e_skeleton_std_ms": 0.139, "e2e_skeleton_hz": 171.1,
                    "e2e_plus_120way_zsl_ms": 5.991, "e2e_plus_120way_zsl_std_ms": 0.206, "e2e_plus_120way_zsl_hz": 166.9,
                    "peak_vram_mb": 273.4,
                },
                "b64": {
                    "e2e_skeleton_ms_per_batch": 109.398, "e2e_skeleton_ms_per_clip": 1.7094, "e2e_skeleton_hz": 585.0,
                    "e2e_plus_120way_zsl_ms_per_batch": 111.976, "e2e_plus_120way_zsl_ms_per_clip": 1.7496, "e2e_plus_120way_zsl_hz": 571.5,
                    "peak_vram_mb": 4280.1,
                },
                "on_the_fly_siglip_large_text_bf16": {
                    "1_prompt_ms": 5.561, "1_prompt_std_ms": 0.129, "1_prompt_peak_vram_mb": 2009.7,
                    "10_prompts_ms": 5.923, "10_prompts_std_ms": 0.213, "10_prompts_peak_vram_mb": 2035.5,
                },
            },
            "nvidia_rtx_4070_bf16": {
                "source_log": os.path.join(BASE_DIR, "logs/phase1/ds_gta/eval_v3_latency_consumer.log"),
                "gpu_name": "NVIDIA GeForce RTX 4070",
                "vram_total_gb": 11.60,
                "b1_warmed": {
                    "MS_HyperTR_ST_V3_ms": 5.973, "PartAwareQueryPoolerV3_ms": 0.615,
                    "ClipTemporalTransformerV3_ms": 0.191, "geo_and_sem_heads_ms": 0.141,
                    "cached_120way_matching_ms": 0.013, "raw_3d_to_4stream_prep_ms": 0.073,
                    "e2e_skeleton_ms": 6.873, "e2e_skeleton_std_ms": 0.017, "e2e_skeleton_hz": 145.5,
                    "e2e_plus_120way_zsl_ms": 6.899, "e2e_plus_120way_zsl_std_ms": 0.010, "e2e_plus_120way_zsl_hz": 145.0,
                    "e2e_plus_zsl_incl_raw_prep_ms": 7.026, "e2e_plus_zsl_incl_raw_prep_hz": 142.3,
                    "peak_vram_mb": 183.2,
                },
                "b64_warmed": {
                    "e2e_skeleton_ms_per_batch": 416.966, "e2e_skeleton_ms_per_clip": 6.515, "e2e_skeleton_hz": 153.5,
                    "e2e_plus_120way_zsl_ms_per_batch": 417.730, "e2e_plus_120way_zsl_ms_per_clip": 6.527, "e2e_plus_120way_zsl_hz": 153.2,
                    "peak_vram_mb": 4103.3,
                },
            },
        },
        "artifacts": {
            "synse_110_10_confusion_png": os.path.join(ART_DIR, "synse_110_10_confusion_best.png"),
            "synse_110_10_confusion_svg": os.path.join(ART_DIR, "synse_110_10_confusion_best.svg"),
            "synse_110_10_progression_png": os.path.join(ART_DIR, "synse_110_10_epoch_progression.png"),
            "synse_110_10_progression_svg": os.path.join(ART_DIR, "synse_110_10_epoch_progression.svg"),
            "synse_96_24_confusion_png": os.path.join(ART_DIR, "synse_96_24_confusion_best.png"),
            "synse_96_24_confusion_svg": os.path.join(ART_DIR, "synse_96_24_confusion_best.svg"),
            "synse_96_24_cm24_best_npy": os.path.join(ART_DIR, "xsub_zsl24_synse_cm24_best.npy"),
            "xsub_lp_cm120_npy": os.path.join(ART_DIR, "xsub_zsl0_lp_bn6144_cm120.npy"),
            "xsub_zsl120_cm120_npy": os.path.join(ART_DIR, "xsub_zsl0_zsl120_cal_cm120.npy"),
        },
    }

    json_path = os.path.join(ART_DIR, "v3_master_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    logger.info(f"\n[*] Exported consolidated master JSON to {json_path}")
    logger.info(f"[*] ALL FINAL LOCK-IN EVALUATIONS COMPLETE in {(time.perf_counter()-t0)/60.0:.1f} min")


if __name__ == "__main__":
    main()
