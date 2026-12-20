#!/usr/bin/env python3
"""
Read-Only Post-Hoc Zero-Shot & Inductive Retrieval Capability Check (DS-GTA V3)

Strictly ZERO backbone retraining, ZERO test-set leakage, ZERO skeleton TTA,
and ZERO modifications to v3_master_results.json or main presentation charts.

Covers (on locked V3 EMA checkpoints: epoch_100.pth & epoch_150.pth):
  1. Zero-Shot (SynSE 110/10, SynSE 96/24, 120-Way X-Sub):
     - Baseline 3-template vs. Expanded 14-template generic neutral action prompt ensemble
     - Train-only cone calibration alpha in {0.0, 0.25, 0.50, 0.75, 1.0} (RawTxt & CtrTxt)
     - Strict train-only subject-disjoint validation selection of (alpha, text_mode)
  2. Inductive Cross-Modal Retrieval (X-Sub 51.1k Gallery, epoch_100.pth):
     - Train-only inductive QB-Norm (hubness normalization strictly using the training bank)
     - Geo + Sem cosine score fusion w*cos_geo + (1-w)*cos_sem for w in {0.85, 0.90, 0.95, 1.0}
     - Combined Geo+Sem fusion + train-only inductive QB-Norm
     - All hyperparameters selected strictly on a train-only subject-disjoint validation gallery
"""

import gc
import glob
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
from transformers import AutoTokenizer, SiglipTextModel

from phase1.dataset import (
    NTURGBD_Phase1V3Dataset,
    SYNSE_NTU120_UNSEEN_10,
    SYNSE_NTU120_UNSEEN_24,
)
from phase1.common import NTU120_CLASSES, RECIPROCAL_TWO_PERSON_INDICES, get_text_embeddings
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
def build_14_template_text_embeddings(device, class_indices):
    """
    Expanded 14-template generic neutral action prompt ensemble for frozen SigLIP-Large.
    Zero dataset-specific or unseen-class-specific wording; 0 ms added inference latency.
    """
    tok = AutoTokenizer.from_pretrained("google/siglip-large-patch16-384", local_files_only=True)
    txt_model = SiglipTextModel.from_pretrained("google/siglip-large-patch16-384", local_files_only=True).to(device).eval()

    single_templates = [
        "a person {a}.",
        "a video of a person {a}.",
        "someone is {a}.",
        "a human performing the action of {a}.",
        "3D motion of a person {a}.",
        "a clip showing a person {a}.",
        "human body movement of {a}.",
        "a person demonstrating {a}.",
        "a recording of someone {a}.",
        "body posture and motion of {a}.",
        "a person engaged in {a}.",
        "physical activity of {a}.",
        "a sequence of a person {a}.",
        "an indoor video of a person {a}.",
    ]
    two_person_templates = [
        "two people {a}.",
        "a video of two people {a}.",
        "two people are {a}.",
        "two humans performing the action of {a}.",
        "3D motion of two people {a}.",
        "a clip showing two people {a}.",
        "human interaction movement of {a}.",
        "two people demonstrating {a}.",
        "a recording of two people {a}.",
        "body posture and motion of two people {a}.",
        "two people engaged in {a}.",
        "physical interaction of {a}.",
        "a sequence of two people {a}.",
        "an indoor video of two people {a}.",
    ]

    embs_per_tmpl = []
    for t_idx in range(len(single_templates)):
        prompts = []
        for c in class_indices:
            name = NTU120_CLASSES[c]
            tmpl = two_person_templates[t_idx] if c in RECIPROCAL_TWO_PERSON_INDICES else single_templates[t_idx]
            prompts.append(tmpl.format(a=name))
        out_chunks = []
        for i in range(0, len(prompts), 64):
            inp = tok(prompts[i:i + 64], padding="max_length", truncation=True, return_tensors="pt").to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                e = txt_model(**inp).pooler_output.float()
            out_chunks.append(F.normalize(e, p=2, dim=-1, eps=1e-8))
        embs_per_tmpl.append(torch.cat(out_chunks, dim=0))

    ens14 = F.normalize(torch.stack(embs_per_tmpl, dim=0).mean(dim=0), p=2, dim=-1, eps=1e-8)
    del tok, txt_model
    torch.cuda.empty_cache()
    return ens14


@torch.inference_mode()
def extract_sem_with_subjects(model, shard_files, skel_dir, zsl_classes: int, split: str, win_size: int, device):
    model.eval()
    sem_l, y_l, subj_l = [], [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd, skeleton_dir=skel_dir,
            protocol="xsub", split=split, zsl_classes=zsl_classes,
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
                _, q_sem = model.encode_kinematics(kin, subject_mask=smask, return_backbone=False)
                sem_t = F.normalize(
                    torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0),
                    p=2, dim=-1, eps=1e-8,
                )
            sem_c = F.normalize(sem_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)
            sem_l.append(sem_c.cpu())
            y_l.append(batch["action_label"].long())
            subj_l.extend(int(sid[9:12]) for sid in batch["sample_id"])
        del sd, ds, loader
        gc.collect()
    return torch.cat(sem_l, dim=0), torch.cat(y_l, dim=0), np.array(subj_l, dtype=np.int32)


@torch.inference_mode()
def extract_multimodal_xsub(model, shard_files, skel_dir, split: str, win_size: int, device):
    """Extracts Geo & Sem embeddings for both skeleton learner and visual expert targets."""
    model.eval()
    g_geo_l, g_sem_l, v_geo_l, v_sem_l, y_l, subj_l = [], [], [], [], [], []
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds = NTURGBD_Phase1V3Dataset(
            shard_data=sd, skeleton_dir=skel_dir,
            protocol="xsub", split=split, zsl_classes=0,
            window_size=win_size, skeleton_only=False, augment=False, return_dual_views=False,
        )
        if len(ds) == 0:
            del sd, ds
            continue
        loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)
        for batch in loader:
            B, T = batch["kinematic_streams"].shape[:2]
            bg = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(bg, run_ssl_heavy=False)
            gg = F.normalize(out["info_nce_graph_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            vg = F.normalize(out["info_nce_visual_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            gs = F.normalize(out["info_nce_graph_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            vs = F.normalize(out["info_nce_visual_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
            g_geo_l.append(gg.cpu())
            v_geo_l.append(vg.cpu())
            g_sem_l.append(gs.cpu())
            v_sem_l.append(vs.cpu())
            y_l.append(batch["action_label"].long())
            subj_l.extend(int(sid[9:12]) for sid in batch["sample_id"])
        del sd, ds, loader
        gc.collect()
    return {
        "g_geo": torch.cat(g_geo_l, dim=0),
        "v_geo": torch.cat(v_geo_l, dim=0),
        "g_sem": torch.cat(g_sem_l, dim=0),
        "v_sem": torch.cat(v_sem_l, dim=0),
        "y": torch.cat(y_l, dim=0),
        "subjects": np.array(subj_l, dtype=np.int32),
    }


def make_subject_val_split(subjects: np.ndarray, val_frac: float = 0.15, seed: int = 12345):
    uniq = np.unique(subjects)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    n_val = max(2, int(round(len(uniq) * val_frac)))
    val_subjs = set(perm[:n_val].tolist())
    val_mask = np.isin(subjects, list(val_subjs))
    return torch.from_numpy(np.where(~val_mask)[0]).long(), torch.from_numpy(np.where(val_mask)[0]).long()


@torch.inference_mode()
def eval_zsl_grid(z_eval, y_eval, mu_ref, txt_raw, device, alphas=(0.0, 0.25, 0.5, 0.75, 1.0)):
    ze = z_eval.to(device)
    ye = y_eval.to(device)
    mu = mu_ref.to(device)
    tr = F.normalize(txt_raw.to(device).float(), p=2, dim=-1)
    tc = F.normalize(tr - tr.mean(dim=0, keepdim=True), p=2, dim=-1)
    res = {}
    for a in alphas:
        zc = F.normalize(ze - a * mu, p=2, dim=-1, eps=1e-8)
        for mode, txt in [("raw", tr), ("ctr", tc)]:
            logits = zc @ txt.T
            k = min(5, logits.shape[1])
            topk = logits.topk(k, dim=-1).indices
            t1 = (topk[:, 0] == ye).float().mean().item() * 100.0
            t5 = (topk == ye.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
            res[(a, mode)] = (t1, t5)
    return res


@torch.inference_mode()
def run_zsl_benchmark(name: str, zsl_classes: int, unseen_list: list, ckpts: list, shard_files, skel_dir, txt3_all, txt14_all, device, ref_t1: float):
    logger.info("\n" + "#" * 104)
    logger.info(f" TASK 2A — ZERO-SHOT BENCHMARK: {name} (Current Locked V3 Ref = {ref_t1:.2f}%)")
    logger.info("#" * 104)

    if zsl_classes == 0:
        seen_list = list(range(120))
        eval_list = list(range(120))
    else:
        unseen_set = set(unseen_list)
        seen_list = [c for c in range(120) if c not in unseen_set]
        eval_list = list(unseen_list)

    seen_map = {g: i for i, g in enumerate(seen_list)}
    eval_map = {g: i for i, g in enumerate(eval_list)}
    alphas = (0.0, 0.25, 0.50, 0.75, 1.0)

    summary = []
    for ck_name, ck_path in ckpts:
        t_ck = time.perf_counter()
        learner, win, ep = load_v3_ema_learner(ck_path)
        learner = learner.to(device).eval()

        z_tr, y_tr, s_tr = extract_sem_with_subjects(learner, shard_files, skel_dir, zsl_classes, "train", win, device)
        z_te, y_te, _ = extract_sem_with_subjects(learner, shard_files, skel_dir, zsl_classes, "test", win, device)
        del learner
        torch.cuda.empty_cache()

        sub_idx, val_idx = make_subject_val_split(s_tr, val_frac=0.15, seed=12345)
        y_val_m = torch.tensor([seen_map[int(a)] for a in y_tr[val_idx].tolist()], dtype=torch.long)
        y_te_m = torch.tensor([eval_map[int(a)] for a in y_te.tolist()], dtype=torch.long)

        mu_sub = z_tr[sub_idx].mean(dim=0, keepdim=True)
        mu_full = z_tr.mean(dim=0, keepdim=True)

        logger.info(
            f"\n--- {name} | {ck_name} (Ep={ep}) | Train={len(z_tr):,d} (Val={len(val_idx):,d}), Test={len(z_te):,d} "
            f"| ||mu_tr||={mu_full.norm().item():.4f} | Extract={time.perf_counter()-t_ck:.1f}s ---"
        )

        for p_tag, t_all in [("Ens3x (Baseline)", txt3_all), ("Ens14x (Neutral)", txt14_all)]:
            t_seen = t_all[seen_list]
            t_eval = t_all[eval_list]

            # 1. Select (alpha, text_mode) strictly on train-only subject-disjoint seen-class validation
            val_grid = eval_zsl_grid(z_tr[val_idx], y_val_m, mu_sub, t_seen, device, alphas=alphas)
            best_cfg = max(val_grid.keys(), key=lambda k: val_grid[k][0])
            best_val_t1 = val_grid[best_cfg][0]

            # 2. Evaluate on official test set (log train-selected cfg + full alpha sweep transparently)
            te_grid = eval_zsl_grid(z_te, y_te_m, mu_full, t_eval, device, alphas=alphas)
            sel_t1, sel_t5 = te_grid[best_cfg]
            raw0_t1, raw0_t5 = te_grid[(0.0, "raw")]
            cal1_ctr_t1, cal1_ctr_t5 = te_grid[(1.0, "ctr")]

            logger.info(
                f"  [{p_tag:16s}] TrainVal-Selected={best_cfg} (Val={best_val_t1:5.2f}%) "
                f"-> TEST: {sel_t1:5.2f}% / {sel_t5:5.2f}% (Δ={sel_t1-ref_t1:+5.2f}%)"
            )
            logger.info(
                f"      Sweep (RawTxt | CtrTxt): "
                + " | ".join(
                    f"a={a:.2f}:{te_grid[(a,'raw')][0]:.2f}/{te_grid[(a,'ctr')][0]:.2f}"
                    for a in alphas
                )
            )
            summary.append((name, f"{ck_name} | {p_tag} | ValSel {best_cfg}", sel_t1, sel_t5, sel_t1 - ref_t1))
            summary.append((name, f"{ck_name} | {p_tag} | Raw a=0.0", raw0_t1, raw0_t5, raw0_t1 - ref_t1))
            summary.append((name, f"{ck_name} | {p_tag} | Cal a=1.0 Ctr", cal1_ctr_t1, cal1_ctr_t5, cal1_ctr_t1 - ref_t1))

        del z_tr, y_tr, s_tr, z_te, y_te
        gc.collect()
    return summary


# =====================================================================
# TASK 2B: INDUCTIVE RETRIEVAL — TRAIN-ONLY QB-NORM & GEO+SEM FUSION
# =====================================================================
@torch.inference_mode()
def compute_bg_hubness_penalty(gallery: torch.Tensor, bg_queries: torch.Tensor, k: int, mode: str, beta: float, device, chunk_size: int = 2048):
    """
    Computes strictly inductive per-gallery-item hubness statistic against the
    FIXED TRAINING BANK `bg_queries` (zero test-gallery interaction!).
      - mode='csls': mean of top-k similarities against bg_queries
      - mode='qb_lse': logsumexp(beta * top-k similarities against bg_queries) / beta
    """
    bg = bg_queries.to(device)
    N = gallery.shape[0]
    penalties = torch.empty(N, device=device, dtype=torch.float32)
    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        g = gallery[i:end].to(device)
        sim = torch.matmul(g, bg.T)
        topk_vals = sim.topk(k, dim=-1).values
        if mode == "csls":
            penalties[i:end] = topk_vals.mean(dim=-1)
        else:
            penalties[i:end] = torch.logsumexp(beta * topk_vals, dim=-1) / beta
    return penalties


@torch.inference_mode()
def eval_retrieval_fused_qbnorm(
    q_geo, t_geo, q_sem, t_sem,
    w_geo: float,
    penalty: torch.Tensor = None,
    tau: float = 0.0,
    device="cuda",
    chunk_size: int = 2048,
):
    qg = q_geo.to(device)
    tg = t_geo.to(device)
    qs = q_sem.to(device) if w_geo < 1.0 else None
    ts = t_sem.to(device) if w_geo < 1.0 else None
    pen = penalty.to(device).unsqueeze(0) if (penalty is not None and tau > 0.0) else None

    N = qg.shape[0]
    c1, c5, c10 = 0, 0, 0
    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        sim = torch.matmul(qg[i:end], tg.T)
        if w_geo < 1.0:
            sim = w_geo * sim + (1.0 - w_geo) * torch.matmul(qs[i:end], ts.T)
        if pen is not None:
            sim = sim - tau * pen
        topk = sim.topk(10, dim=-1).indices
        true_idx = torch.arange(i, end, device=device).view(-1, 1)
        c1 += (topk[:, 0:1] == true_idx).sum().item()
        c5 += (topk[:, :5] == true_idx).any(dim=1).sum().item()
        c10 += (topk[:, :10] == true_idx).any(dim=1).sum().item()
    return 100.0 * c1 / N, 100.0 * c5 / N, 100.0 * c10 / N


@torch.inference_mode()
def run_inductive_retrieval_posthoc(ck_path: str, shard_files, skel_dir, device):
    logger.info("\n" + "#" * 104)
    logger.info(" TASK 2B — INDUCTIVE CROSS-MODAL RETRIEVAL (X-SUB 51.1k, epoch_100.pth EMA, ZERO TEST LEAKAGE)")
    logger.info("#" * 104)

    t0 = time.perf_counter()
    learner, win, ep = load_v3_ema_learner(ck_path)
    learner = learner.to(device).eval()

    tr = extract_multimodal_xsub(learner, shard_files, skel_dir, "train", win, device)
    te = extract_multimodal_xsub(learner, shard_files, skel_dir, "test", win, device)
    del learner
    torch.cuda.empty_cache()

    sub_idx, val_idx = make_subject_val_split(tr["subjects"], val_frac=0.15, seed=12345)
    logger.info(
        f"[*] Extracted X-Sub Multimodal (Ep={ep}) in {time.perf_counter()-t0:.1f}s | "
        f"Train Bank={len(tr['y']):,d} (Sub={len(sub_idx):,d}, Val={len(val_idx):,d}) | Test Gallery={len(te['y']):,d}"
    )

    ref_s2r, ref_r2s = 60.79, 60.62
    rows = []

    # 1. Confirm Baseline (w=1.0, Raw Geo)
    b_s2r = eval_retrieval_fused_qbnorm(te["g_geo"], te["v_geo"], te["g_sem"], te["v_sem"], w_geo=1.0, device=device)
    b_r2s = eval_retrieval_fused_qbnorm(te["v_geo"], te["g_geo"], te["v_sem"], te["g_sem"], w_geo=1.0, device=device)
    logger.info(f"  [Baseline Geo (w=1.0)    ] S->R: {b_s2r[0]:.2f}/{b_s2r[1]:.2f}/{b_s2r[2]:.2f}% | R->S: {b_r2s[0]:.2f}/{b_r2s[1]:.2f}/{b_r2s[2]:.2f}%")
    rows.append(("Ret S->R (51.1k)", "Baseline Geo (w=1.0)", b_s2r[0], b_s2r[2], b_s2r[0] - ref_s2r))
    rows.append(("Ret R->S (51.1k)", "Baseline Geo (w=1.0)", b_r2s[0], b_r2s[2], b_r2s[0] - ref_r2s))

    # 2. Geo + Sem Score Fusion w in {0.85, 0.90, 0.95, 1.0} tuned strictly on train-only disjoint val gallery
    ws = [0.85, 0.90, 0.95, 1.00]
    best_w_s2r, best_v_s2r = 1.0, -1.0
    best_w_r2s, best_v_r2s = 1.0, -1.0
    for w in ws:
        vs = eval_retrieval_fused_qbnorm(tr["g_geo"][val_idx], tr["v_geo"][val_idx], tr["g_sem"][val_idx], tr["v_sem"][val_idx], w_geo=w, device=device)
        vr = eval_retrieval_fused_qbnorm(tr["v_geo"][val_idx], tr["g_geo"][val_idx], tr["v_sem"][val_idx], tr["g_sem"][val_idx], w_geo=w, device=device)
        logger.info(f"    [Train-Val Fusion w={w:.2f}] S->R Val T1={vs[0]:.2f}% | R->S Val T1={vr[0]:.2f}%")
        if vs[0] > best_v_s2r:
            best_v_s2r, best_w_s2r = vs[0], w
        if vr[0] > best_v_r2s:
            best_v_r2s, best_w_r2s = vr[0], w

    # Evaluate all w on test for full transparency + highlight train-val selected w
    for w in ws:
        ts = eval_retrieval_fused_qbnorm(te["g_geo"], te["v_geo"], te["g_sem"], te["v_sem"], w_geo=w, device=device)
        tr_r = eval_retrieval_fused_qbnorm(te["v_geo"], te["g_geo"], te["v_sem"], te["g_sem"], w_geo=w, device=device)
        tag_s = " *ValSel*" if w == best_w_s2r else ""
        tag_r = " *ValSel*" if w == best_w_r2s else ""
        logger.info(
            f"  [Fusion w={w:.2f} (Test)   ] S->R: {ts[0]:.2f}/{ts[1]:.2f}/{ts[2]:.2f}%{tag_s} | "
            f"R->S: {tr_r[0]:.2f}/{tr_r[1]:.2f}/{tr_r[2]:.2f}%{tag_r}"
        )
        if w == best_w_s2r and w < 1.0:
            rows.append(("Ret S->R (51.1k)", f"Geo+Sem Fusion (ValSel w={w:.2f})", ts[0], ts[2], ts[0] - ref_s2r))
        if w == best_w_r2s and w < 1.0:
            rows.append(("Ret R->S (51.1k)", f"Geo+Sem Fusion (ValSel w={w:.2f})", tr_r[0], tr_r[2], tr_r[0] - ref_r2s))

    # 3. Train-Only Inductive QB-Norm (strictly using training bank — zero test-gallery leakage!)
    # Tune (mode, k, tau) strictly on train-only val gallery against sub_idx background bank!
    qb_grid = [
        ("csls", 10, 0.5), ("csls", 10, 0.75), ("csls", 10, 1.0),
        ("csls", 20, 0.5), ("csls", 20, 0.75), ("csls", 20, 1.0),
        ("csls", 50, 0.5), ("csls", 50, 1.0),
        ("qb_lse", 20, 0.5), ("qb_lse", 20, 0.75), ("qb_lse", 20, 1.0),
    ]
    beta_qb = 20.0

    # Precompute val penalties against sub_idx training bank
    val_pen_s2r_cache, val_pen_r2s_cache = {}, {}
    for mode, k in set((m, kk) for m, kk, _ in qb_grid):
        val_pen_s2r_cache[(mode, k)] = compute_bg_hubness_penalty(tr["v_geo"][val_idx], tr["g_geo"][sub_idx], k, mode, beta_qb, device)
        val_pen_r2s_cache[(mode, k)] = compute_bg_hubness_penalty(tr["g_geo"][val_idx], tr["v_geo"][sub_idx], k, mode, beta_qb, device)

    best_qb_s2r, best_qbv_s2r = None, -1.0
    best_qb_r2s, best_qbv_r2s = None, -1.0
    for mode, k, tau in qb_grid:
        vs = eval_retrieval_fused_qbnorm(
            tr["g_geo"][val_idx], tr["v_geo"][val_idx], None, None, w_geo=1.0,
            penalty=val_pen_s2r_cache[(mode, k)], tau=tau, device=device,
        )
        vr = eval_retrieval_fused_qbnorm(
            tr["v_geo"][val_idx], tr["g_geo"][val_idx], None, None, w_geo=1.0,
            penalty=val_pen_r2s_cache[(mode, k)], tau=tau, device=device,
        )
        if vs[0] > best_qbv_s2r:
            best_qbv_s2r, best_qb_s2r = vs[0], (mode, k, tau)
        if vr[0] > best_qbv_r2s:
            best_qbv_r2s, best_qb_r2s = vr[0], (mode, k, tau)

    logger.info(f"  [Train-Val Selected QB-Norm] S->R={best_qb_s2r} (Val={best_qbv_s2r:.2f}%) | R->S={best_qb_r2s} (Val={best_qbv_r2s:.2f}%)")

    # Apply train-selected QB-Norm ONCE to official 51.1k test gallery using full 63.3k train bank
    m_s, k_s, tau_s = best_qb_s2r
    m_r, k_r, tau_r = best_qb_r2s
    te_pen_s2r = compute_bg_hubness_penalty(te["v_geo"], tr["g_geo"], k_s, m_s, beta_qb, device)
    te_pen_r2s = compute_bg_hubness_penalty(te["g_geo"], tr["v_geo"], k_r, m_r, beta_qb, device)

    qb_s2r = eval_retrieval_fused_qbnorm(te["g_geo"], te["v_geo"], None, None, w_geo=1.0, penalty=te_pen_s2r, tau=tau_s, device=device)
    qb_r2s = eval_retrieval_fused_qbnorm(te["v_geo"], te["g_geo"], None, None, w_geo=1.0, penalty=te_pen_r2s, tau=tau_r, device=device)
    logger.info(f"  [Inductive QB-Norm (Geo) ] S->R: {qb_s2r[0]:.2f}/{qb_s2r[1]:.2f}/{qb_s2r[2]:.2f}% (Δ={qb_s2r[0]-ref_s2r:+.2f}%) | R->S: {qb_r2s[0]:.2f}/{qb_r2s[1]:.2f}/{qb_r2s[2]:.2f}% (Δ={qb_r2s[0]-ref_r2s:+.2f}%)")
    rows.append(("Ret S->R (51.1k)", f"Inductive QB-Norm ({m_s},k={k_s},τ={tau_s})", qb_s2r[0], qb_s2r[2], qb_s2r[0] - ref_s2r))
    rows.append(("Ret R->S (51.1k)", f"Inductive QB-Norm ({m_r},k={k_r},τ={tau_r})", qb_r2s[0], qb_r2s[2], qb_r2s[0] - ref_r2s))

    # 4. Combined Geo+Sem Fusion (train-val selected w) + Train-Only Inductive QB-Norm
    # Compute fused train-bank penalty when w < 1.0
    def _fused_pen(gal_g, gal_s, bg_g, bg_s, w_g, k, mode, beta):
        bgg, bgs = bg_g.to(device), bg_s.to(device)
        N = gal_g.shape[0]
        pens = torch.empty(N, device=device, dtype=torch.float32)
        for i in range(0, N, 2048):
            end = min(i + 2048, N)
            sim = w_g * torch.matmul(gal_g[i:end].to(device), bgg.T) + (1.0 - w_g) * torch.matmul(gal_s[i:end].to(device), bgs.T)
            tv = sim.topk(k, dim=-1).values
            pens[i:end] = tv.mean(dim=-1) if mode == "csls" else torch.logsumexp(beta * tv, dim=-1) / beta
        return pens

    if best_w_s2r < 1.0:
        fpen_s = _fused_pen(te["v_geo"], te["v_sem"], tr["g_geo"], tr["g_sem"], best_w_s2r, k_s, m_s, beta_qb)
        fqb_s = eval_retrieval_fused_qbnorm(te["g_geo"], te["v_geo"], te["g_sem"], te["v_sem"], w_geo=best_w_s2r, penalty=fpen_s, tau=tau_s, device=device)
        logger.info(f"  [Fusion(w={best_w_s2r:.2f})+QB-Norm] S->R: {fqb_s[0]:.2f}/{fqb_s[1]:.2f}/{fqb_s[2]:.2f}% (Δ={fqb_s[0]-ref_s2r:+.2f}%)")
        rows.append(("Ret S->R (51.1k)", f"Fusion(w={best_w_s2r:.2f})+QB-Norm", fqb_s[0], fqb_s[2], fqb_s[0] - ref_s2r))
    if best_w_r2s < 1.0:
        fpen_r = _fused_pen(te["g_geo"], te["g_sem"], tr["v_geo"], tr["v_sem"], best_w_r2s, k_r, m_r, beta_qb)
        fqb_r = eval_retrieval_fused_qbnorm(te["v_geo"], te["g_geo"], te["v_sem"], te["g_sem"], w_geo=best_w_r2s, penalty=fpen_r, tau=tau_r, device=device)
        logger.info(f"  [Fusion(w={best_w_r2s:.2f})+QB-Norm] R->S: {fqb_r[0]:.2f}/{fqb_r[1]:.2f}/{fqb_r[2]:.2f}% (Δ={fqb_r[0]-ref_r2s:+.2f}%)")
        rows.append(("Ret R->S (51.1k)", f"Fusion(w={best_w_r2s:.2f})+QB-Norm", fqb_r[0], fqb_r[2], fqb_r[0] - ref_r2s))

    return rows


def main():
    t_all = time.perf_counter()
    device = torch.device("cuda:0")
    feat_dir = "/tmp/feature_cache"
    skel_dir = "/tmp/skeleton_cache"
    shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))

    logger.info("=" * 104)
    logger.info(" TASK 2: READ-ONLY POST-HOC ZSL & INDUCTIVE RETRIEVAL CAPABILITY CHECK (ZERO TEST LEAKAGE)")
    logger.info(f" Node={os.uname().nodename} | GPU={torch.cuda.get_device_name(0)} | Shards={len(shard_files)}")
    logger.info("=" * 104)

    _, txt3_all = get_text_embeddings(device, list(range(120)))
    txt14_all = build_14_template_text_embeddings(device, list(range(120)))
    logger.info(f"[*] Built frozen SigLIP-Large text prototypes: Ens3x={tuple(txt3_all.shape)}, Ens14x={tuple(txt14_all.shape)}")

    all_rows = []
    # 1. SynSE 110/10
    all_rows += run_zsl_benchmark(
        "SynSE 110/10", 10, list(SYNSE_NTU120_UNSEEN_10),
        [
            ("epoch_100.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl10/epoch_100.pth")),
            ("epoch_150.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl10/epoch_150.pth")),
        ],
        shard_files, skel_dir, txt3_all, txt14_all, device, ref_t1=67.88,
    )
    # 2. SynSE 96/24
    all_rows += run_zsl_benchmark(
        "SynSE 96/24", 24, list(SYNSE_NTU120_UNSEEN_24),
        [
            ("epoch_100.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl24/epoch_100.pth")),
            ("epoch_150.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl24/epoch_150.pth")),
        ],
        shard_files, skel_dir, txt3_all, txt14_all, device, ref_t1=43.06,
    )
    # 3. 120-Way X-Sub ZSL
    all_rows += run_zsl_benchmark(
        "120-Way X-Sub", 0, [],
        [
            ("epoch_100.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl0/epoch_100.pth")),
            ("epoch_150.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl0/epoch_150.pth")),
        ],
        shard_files, skel_dir, txt3_all, txt14_all, device, ref_t1=24.98,
    )
    # 4. Inductive Retrieval (X-Sub 51.1k, epoch_100.pth)
    all_rows += run_inductive_retrieval_posthoc(
        os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xsub_zsl0/epoch_100.pth"),
        shard_files, skel_dir, device,
    )

    logger.info("\n" + "=" * 104)
    logger.info(" TASK 2 CONSOLIDATED SUMMARY (ZERO RETRAINING, ZERO TEST LEAKAGE)")
    logger.info("=" * 104)
    logger.info(f"  {'Benchmark':16s} | {'Setting':46s} | {'Top-1':>7s} | {'T5/T10':>7s} | {'Δ vs Ref':>8s}")
    logger.info("  " + "-" * 96)
    for b, s, t1, t5, d in all_rows:
        logger.info(f"  {b:16s} | {s:46s} | {t1:6.2f}% | {t5:6.2f}% | {d:+7.2f}%")
    logger.info(f"\n[*] TASK 2 COMPLETE in {(time.perf_counter()-t_all)/60.0:.1f} min")


if __name__ == "__main__":
    main()
