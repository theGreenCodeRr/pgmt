#!/usr/bin/env python3
"""
Step 1 & Step 4.1 Lock-In Sync Script (DS-GTA V3, Ens14x Neutral Prompts):
  1. Apples-to-Apples Ens14x evaluation of Frozen RGB SigLIP-Large visual expert (~439M)
     on 120-Way X-Sub (N=51,108), SynSE 110/10 (N=4,259), and SynSE 96/24 (N=9,922)
     under both Raw (alpha=0.0) and train-only Calibrated (alpha=1.0, RawTxt & CtrTxt).
  2. Apples-to-Apples Ens14x evaluation of all_zsl0/epoch_100.pth (Full-Corpus 120-Way ZSL,
     N=51,108 X-Sub test subset) so main4 Panel (a) is 100% Ens14x consistent.
  3. Re-export closed-set .npy confusion matrices under locked Ens14x + train-only (alpha=1.0, CtrTxt):
     - SynSE 110/10: xsub_zsl10_synse_cm10_ens14x_{ep10,ep100,ep200}.npy
     - SynSE 96/24 : xsub_zsl24_synse_cm24_ens14x_ep100.npy
     (Preserves legacy Ens3x .npy files untouched for full auditability.)
"""

import gc
import glob
import json
import logging
import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import time

os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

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
from phase1.eval.eval_posthoc_zsl_ret import (
    BASE_DIR,
    build_14_template_text_embeddings,
    extract_sem_with_subjects,
    load_v3_ema_learner,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)

ART_DIR = os.path.join(BASE_DIR, "eval_artifacts/phase1_ds_gta")


def compute_cm(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


@torch.inference_mode()
def eval_zsl_ens14(z_te, y_te, mu_tr, txt_ens14_subset, device):
    zt = z_te.to(device)
    yt = y_te.to(device)
    mu = mu_tr.to(device)
    tr = F.normalize(txt_ens14_subset.to(device).float(), p=2, dim=-1)
    tc = F.normalize(tr - tr.mean(dim=0, keepdim=True), p=2, dim=-1)

    res = {}
    preds_cal_ctr = None
    for alpha in (0.0, 1.0):
        zc = F.normalize(zt - alpha * mu, p=2, dim=-1, eps=1e-8)
        for mode, txt in [("raw", tr), ("ctr", tc)]:
            logits = zc @ txt.T
            k = min(5, logits.shape[1])
            topk = logits.topk(k, dim=-1).indices
            t1 = (topk[:, 0] == yt).float().mean().item() * 100.0
            t5 = (topk == yt.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
            res[(alpha, mode)] = (t1, t5)
            if alpha == 1.0 and mode == "ctr":
                preds_cal_ctr = topk[:, 0].cpu().numpy()
    return res, preds_cal_ctr


@torch.inference_mode()
def eval_frozen_rgb_expert_ens14(shard_files, skel_dir, zsl_classes: int, eval_list: list, txt14_all, device):
    eval_map = {g: i for i, g in enumerate(eval_list)}
    tr_l, te_l, y_te_l = [], [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        for split, dst_v, dst_y in [("train", tr_l, None), ("test", te_l, y_te_l)]:
            ds = DSGTADataset(
                shard_data=sd, skeleton_dir=skel_dir,
                protocol="xsub", split=split, zsl_classes=zsl_classes,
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
                dst_y.append(torch.tensor([eval_map[int(a)] for a in ds.actions], dtype=torch.long))
            del ds, sg, v
        del sd
        gc.collect()

    v_tr = torch.cat(tr_l, dim=0)
    v_te = torch.cat(te_l, dim=0)
    y_te = torch.cat(y_te_l, dim=0)
    mu_tr = v_tr.mean(dim=0, keepdim=True)
    res, _ = eval_zsl_ens14(v_te, y_te, mu_tr, txt14_all[eval_list], device)
    tag = {0: "120-Way X-Sub", 10: "SynSE 110/10", 24: "SynSE 96/24"}[zsl_classes]
    logger.info(
        f"[Frozen RGB SigLIP-L Expert | Ens14x | {tag:13s}] "
        f"Tr={len(v_tr):,d}, Te={len(v_te):,d}, ||mu||={mu_tr.norm().item():.4f}\n"
        f"    Raw (a=0.0): RawTxt={res[(0.0,'raw')][0]:5.2f}%/{res[(0.0,'raw')][1]:5.2f}% | CtrTxt={res[(0.0,'ctr')][0]:5.2f}%/{res[(0.0,'ctr')][1]:5.2f}%\n"
        f"    Cal (a=1.0): RawTxt={res[(1.0,'raw')][0]:5.2f}%/{res[(1.0,'raw')][1]:5.2f}% | CtrTxt={res[(1.0,'ctr')][0]:5.2f}%/{res[(1.0,'ctr')][1]:5.2f}%"
    )
    del v_tr, v_te, y_te, mu_tr
    gc.collect()
    return {
        "raw_a0_rawtxt": [round(res[(0.0, "raw")][0], 2), round(res[(0.0, "raw")][1], 2)],
        "raw_a0_ctrtxt": [round(res[(0.0, "ctr")][0], 2), round(res[(0.0, "ctr")][1], 2)],
        "cal_a1_rawtxt": [round(res[(1.0, "raw")][0], 2), round(res[(1.0, "raw")][1], 2)],
        "cal_a1_ctrtxt": [round(res[(1.0, "ctr")][0], 2), round(res[(1.0, "ctr")][1], 2)],
    }


@torch.inference_mode()
def eval_all_zsl0_ep100_ens14(ck_path: str, shard_files, skel_dir, txt14_all, device):
    xsub_train_subjects = {
        1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35,
        38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78,
        80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
    }
    learner, win, ep = load_v3_ema_learner(ck_path)
    learner = learner.to(device).eval()
    sem_l, y_l, is_te_l = [], [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd, skeleton_dir=skel_dir,
            protocol="all", split="all", zsl_classes=0,
            window_size=win, skeleton_only=True, augment=False, return_dual_views=False,
        )
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        for batch in loader:
            kin = batch["kinematic_streams"].to(device, non_blocking=True)
            smask = batch["subject_mask"].to(device, non_blocking=True)
            B, T = kin.shape[:2]
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, q_sem = learner.encode_kinematics(kin, subject_mask=smask, return_backbone=False)
                sem_t = F.normalize(torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)
            sem_c = F.normalize(sem_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)
            sem_l.append(sem_c.cpu())
            y_l.append(batch["action_label"].long())
            is_te_l.append(torch.tensor([int(sid[9:12]) not in xsub_train_subjects for sid in batch["sample_id"]], dtype=torch.bool))
        del sd, ds, loader
        gc.collect()
    del learner
    torch.cuda.empty_cache()

    z_all = torch.cat(sem_l, dim=0)
    y_all = torch.cat(y_l, dim=0)
    mask_te = torch.cat(is_te_l, dim=0)
    mu_all = z_all.mean(dim=0, keepdim=True)
    res, _ = eval_zsl_ens14(z_all[mask_te], y_all[mask_te], mu_all, txt14_all, device)
    logger.info(
        f"[all_zsl0 ep100 EMA | Ens14x | Transductive 120-Way N={int(mask_te.sum()):,d}] ||mu||={mu_all.norm().item():.4f}\n"
        f"    Raw (a=0.0): RawTxt={res[(0.0,'raw')][0]:5.2f}%/{res[(0.0,'raw')][1]:5.2f}%\n"
        f"    Cal (a=1.0): RawTxt={res[(1.0,'raw')][0]:5.2f}%/{res[(1.0,'raw')][1]:5.2f}% | CtrTxt={res[(1.0,'ctr')][0]:5.2f}%/{res[(1.0,'ctr')][1]:5.2f}%"
    )
    return {
        "raw_a0_rawtxt": [round(res[(0.0, "raw")][0], 2), round(res[(0.0, "raw")][1], 2)],
        "cal_a1_rawtxt": [round(res[(1.0, "raw")][0], 2), round(res[(1.0, "raw")][1], 2)],
        "cal_a1_ctrtxt": [round(res[(1.0, "ctr")][0], 2), round(res[(1.0, "ctr")][1], 2)],
    }


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    feat_dir = "/tmp/feature_cache"
    skel_dir = "/tmp/skeleton_cache"
    shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))

    logger.info("=" * 100)
    logger.info(" STEP 1 & STEP 4.1: ENS14X FROZEN VISUAL EXPERT + FULL-CORPUS ZSL + CONFUSION MATRIX SYNC")
    logger.info(f" Node={os.uname().nodename} | GPU={torch.cuda.get_device_name(0)} | Shards={len(shard_files)}")
    logger.info("=" * 100)

    txt14_all = build_14_template_text_embeddings(device, list(range(120)))

    # --- STEP 1: Frozen RGB SigLIP-Large Visual Expert under exact Ens14x ---
    logger.info("\n--- STEP 1A: Frozen RGB SigLIP-Large Visual Expert (Ens14x) ---")
    exp_120 = eval_frozen_rgb_expert_ens14(shard_files, skel_dir, 0, list(range(120)), txt14_all, device)
    exp_10 = eval_frozen_rgb_expert_ens14(shard_files, skel_dir, 10, list(SYNSE_NTU120_UNSEEN_10), txt14_all, device)
    exp_24 = eval_frozen_rgb_expert_ens14(shard_files, skel_dir, 24, list(SYNSE_NTU120_UNSEEN_24), txt14_all, device)

    logger.info("\n--- STEP 1B: Full-Corpus all_zsl0 ep100 EMA (Ens14x, Apples-to-Apples for main4 Panel a) ---")
    all_120 = eval_all_zsl0_ep100_ens14(
        os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/all_zsl0/epoch_100.pth"),
        shard_files, skel_dir, txt14_all, device,
    )

    # --- STEP 4.1: Re-export Closed-Set Ens14x Confusion Matrices (.npy) ---
    logger.info("\n--- STEP 4.1: Exporting Locked Ens14x (alpha=1.0, CtrTxt) Confusion Matrices ---")
    cm_jobs = [
        ("SynSE 110/10 Ep 10", 10, list(SYNSE_NTU120_UNSEEN_10),
         os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl10/epoch_10.pth"),
         "xsub_zsl10_synse_cm10_ens14x_ep10.npy"),
        ("SynSE 110/10 Ep 100", 10, list(SYNSE_NTU120_UNSEEN_10),
         os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl10/epoch_100.pth"),
         "xsub_zsl10_synse_cm10_ens14x_ep100.npy"),
        ("SynSE 110/10 Ep 200", 10, list(SYNSE_NTU120_UNSEEN_10),
         os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl10/latest.pth"),
         "xsub_zsl10_synse_cm10_ens14x_ep200.npy"),
        ("SynSE 96/24 Ep 100", 24, list(SYNSE_NTU120_UNSEEN_24),
         os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl24/epoch_100.pth"),
         "xsub_zsl24_synse_cm24_ens14x_ep100.npy"),
    ]

    cm_summary = {}
    for label, zsl_c, u_list, ck_path, out_name in cm_jobs:
        u_map = {g: i for i, g in enumerate(u_list)}
        learner, win, ep = load_v3_ema_learner(ck_path)
        learner = learner.to(device).eval()
        z_tr, _, _ = extract_sem_with_subjects(learner, shard_files, skel_dir, zsl_c, "train", win, device)
        z_te, y_te, _ = extract_sem_with_subjects(learner, shard_files, skel_dir, zsl_c, "test", win, device)
        del learner
        torch.cuda.empty_cache()

        y_m = torch.tensor([u_map[int(a)] for a in y_te.tolist()], dtype=torch.long)
        mu_tr = z_tr.mean(dim=0, keepdim=True)
        res, preds = eval_zsl_ens14(z_te, y_m, mu_tr, txt14_all[u_list], device)
        cm = compute_cm(y_m.numpy(), preds, len(u_list))
        out_p = os.path.join(ART_DIR, out_name)
        np.save(out_p, cm)
        acc_check = 100.0 * np.trace(cm) / cm.sum()
        logger.info(
            f"  [{label:20s} (Ep={ep:3d})] Saved {out_name} | "
            f"Cal(a=1,Ctr) Top-1={res[(1.0,'ctr')][0]:.2f}% (CM trace={acc_check:.2f}%), Top-5={res[(1.0,'ctr')][1]:.2f}%"
        )
        cm_summary[out_name] = {
            "epoch": ep,
            "top1": round(res[(1.0, "ctr")][0], 2),
            "top5": round(res[(1.0, "ctr")][1], 2),
        }
        del z_tr, z_te, y_te, mu_tr
        gc.collect()

    out_json = os.path.join(ART_DIR, "ens14x_sync_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "frozen_rgb_siglip_large_ens14x": {"xsub_120way": exp_120, "synse_110_10": exp_10, "synse_96_24": exp_24},
                "all_zsl0_ep100_ens14x": all_120,
                "cm_exports": cm_summary,
            },
            f,
            indent=2,
        )
    logger.info(f"\n[*] Saved sync summary to {out_json} in {(time.perf_counter()-t0)/60.0:.1f} min")


if __name__ == "__main__":
    main()
