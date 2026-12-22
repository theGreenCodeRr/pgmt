#!/usr/bin/env python3
"""
Phase 2 Wrapper Trainer for Extended NTU-60 & NTU-120 Zero-Shot DS-GTA Splits.

Imports the locked Phase 1 DS-GTA architecture, losses, and shard-training step
directly from `phase1` without modifying any file inside `phase1/`.
Saves checkpoints to checkpoints/phase2/ds_gta_splits/<split_name>/.
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse
import gc
import glob
import logging
import math
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from phase1.architecture import KinematicEMATeacherV3, PGMTPhase1V3
from phase1.common import NTU120_CLASSES
from phase1.train import (
    LOSS_KEYS,
    build_param_groups,
    cleanup_distributed,
    get_cross_modal_taper,
    get_lr_lambda,
    get_sem_weight,
    get_trainable_state_dict,
    load_cached_siglip_text_embeddings,
    setup_distributed,
    train_shard,
)
from phase2.ntu_zsl_splits.dataset import NTUZSLSplitDataset
from phase2.ntu_zsl_splits.splits import ZSL_SPLITS, get_split_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)


@torch.inference_mode()
def run_split_validation_probe(
    model_raw: PGMTPhase1V3,
    shard_file: str,
    skeleton_dir: str,
    split_name: str,
    window_size: int,
    device: torch.device,
    siglip_text_emb: torch.Tensor = None,
) -> dict:
    """Leak-free seen-class validation probe on shard 0 (never touches unseen test classes)."""
    model_raw.eval()
    cfg = get_split_config(split_name)
    num_classes = int(cfg["num_classes"])
    shard_data = torch.load(shard_file, map_location="cpu", weights_only=True, mmap=True)

    ds_tr = NTUZSLSplitDataset(
        shard_data=shard_data, split_name=split_name, split="train",
        skeleton_dir=skeleton_dir, window_size=window_size,
        skeleton_only=True, augment=False, return_dual_views=False,
    )
    ds_te = NTUZSLSplitDataset(
        shard_data=shard_data, split_name=split_name, split="val_seen",
        skeleton_dir=skeleton_dir, window_size=window_size,
        skeleton_only=False, augment=False, return_dual_views=False,
    )

    tr_loader = DataLoader(ds_tr, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    def _encode_split(loader, collect_visual: bool = False):
        bb_l, t6_l, sem_l, fus_l, y_l = [], [], [], [], []
        sem_pos_sum, sem_cnt = 0.0, 0
        dv_g_l, dv_v_l = [], []
        motion_drop_sum, motion_cnt = 0.0, 0
        q_orth_sum, q_orth_cnt = 0.0, 0

        for b_idx, batch in enumerate(loader):
            kin = batch["kinematic_streams"].to(device, non_blocking=True)
            smask = batch["subject_mask"].to(device, non_blocking=True)
            B, T = kin.shape[:2]

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                q_geo, q_sem, q_graph = model_raw.encode_kinematics(kin, subject_mask=smask, return_backbone=True)
                g_geo_t = F.normalize(q_geo.mean(dim=1).float(), p=2, dim=-1, eps=1e-8).view(B, T, -1)
                g_sem_t = F.normalize(q_sem.mean(dim=1).float(), p=2, dim=-1, eps=1e-8).view(B, T, -1)
                bb_t = F.normalize(q_graph.mean(dim=2).float(), p=2, dim=-1, eps=1e-8)

            g_geo_c = F.normalize(g_geo_t.mean(dim=1), p=2, dim=-1, eps=1e-8)
            g_sem_c = F.normalize(g_sem_t.mean(dim=1), p=2, dim=-1, eps=1e-8)
            bb_c = F.normalize(bb_t.mean(dim=1), p=2, dim=-1, eps=1e-8)
            t6_c = F.normalize(bb_t.reshape(B, -1), p=2, dim=-1, eps=1e-8)
            fus_c = F.normalize(torch.cat([g_geo_c, g_sem_c], dim=-1), p=2, dim=-1, eps=1e-8)

            bb_l.append(bb_c.cpu())
            t6_l.append(t6_c.cpu())
            sem_l.append(g_sem_c.cpu())
            fus_l.append(fus_c.cpu())
            y_l.append(batch["action_label"])

            if collect_visual:
                qn = F.normalize(q_graph.float().reshape(B * T, 4, -1), p=2, dim=-1, eps=1e-8)
                gram = torch.bmm(qn, qn.transpose(1, 2)).abs()
                off_mean = (gram.sum(dim=(1, 2)) - 4.0).mean().item() / 12.0
                q_orth_sum += off_mean * B
                q_orth_cnt += B

                v_sem = F.normalize(batch["siglip_global"].to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-8)
                v_sem_c = F.normalize(v_sem.mean(dim=1), p=2, dim=-1, eps=1e-8)
                sem_pos_sum += (g_sem_c * v_sem_c).sum(dim=-1).sum().item()
                sem_cnt += B

                dv_g = F.normalize(g_sem_t[:, 4:6].mean(dim=1) - g_sem_t[:, 0:2].mean(dim=1), p=2, dim=-1, eps=1e-8)
                dv_v = F.normalize(v_sem[:, 4:6].mean(dim=1) - v_sem[:, 0:2].mean(dim=1), p=2, dim=-1, eps=1e-8)
                dv_g_l.append(dv_g.cpu())
                dv_v_l.append(dv_v.cpu())

                if b_idx == 0:
                    kin_zm = kin.clone()
                    kin_zm[:, :, 2] = 0.0
                    kin_zm[:, :, 3] = 0.0
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, _, qg_zm = model_raw.encode_kinematics(kin_zm, subject_mask=smask, return_backbone=True)
                        bb_zm = F.normalize(qg_zm.mean(dim=(1, 2)).float(), p=2, dim=-1, eps=1e-8)
                    motion_drop_sum += (1.0 - (bb_c * bb_zm).sum(dim=-1)).sum().item()
                    motion_cnt += B

        if not bb_l:
            return None
        res = {
            "bb": torch.cat(bb_l, 0),
            "t6": torch.cat(t6_l, 0),
            "sem": torch.cat(sem_l, 0),
            "fus": torch.cat(fus_l, 0),
            "y": torch.cat(y_l, 0),
        }
        if collect_visual:
            res["sem_pos_cos"] = sem_pos_sum / max(1, sem_cnt)
            res["q_orth"] = q_orth_sum / max(1, q_orth_cnt)
            res["motion_sens"] = motion_drop_sum / max(1, motion_cnt)
            dg = torch.cat(dv_g_l, 0)
            dv = torch.cat(dv_v_l, 0)
            n_eval = min(256, dg.shape[0])
            sim_d = dg[:n_eval] @ dv[:n_eval].T
            res["delta_r1"] = (sim_d.argmax(dim=1) == torch.arange(n_eval)).float().mean().item() * 100.0
        return res

    tr = _encode_split(tr_loader, collect_visual=False)
    te = _encode_split(te_loader, collect_visual=True)
    del shard_data, ds_tr, ds_te, tr_loader, te_loader
    gc.collect()
    model_raw.train()

    if tr is None or te is None:
        return {
            "val_knn_backbone": 0.0, "val_knn_temp6": 0.0, "val_knn_fused": 0.0,
            "val_zsl_seen": 0.0, "val_sem_pos_cos": 0.0, "val_delta_r1_256": 0.0,
            "val_motion_sens": 0.0, "val_query_orth": 0.0, "val_erank": 0.0,
        }

    def _knn1(tr_f, tr_y, te_f, te_y):
        sim = te_f @ tr_f.T
        preds = tr_y[sim.argmax(dim=1)]
        return (preds == te_y).float().mean().item() * 100.0

    knn_bb = _knn1(tr["bb"], tr["y"], te["bb"], te["y"])
    knn_t6 = _knn1(tr["t6"], tr["y"], te["t6"], te["y"])
    knn_fus = _knn1(tr["fus"], tr["y"], te["fus"], te["y"])
    x_c = te["bb"][:512]
    svals = torch.linalg.svdvals(x_c - x_c.mean(dim=0, keepdim=True))
    p = (svals ** 2) / (svals ** 2).sum().clamp(min=1e-12)
    erank = math.exp(-(p * p.clamp(min=1e-12).log()).sum().item())

    zsl_acc = 0.0
    if siglip_text_emb is not None:
        t_sub = siglip_text_emb[:num_classes]
        logits = te["sem"] @ t_sub.T
        zsl_acc = (logits.argmax(dim=1) == te["y"]).float().mean().item() * 100.0

    return {
        "val_knn_backbone": knn_bb,
        "val_knn_temp6": knn_t6,
        "val_knn_fused": knn_fus,
        "val_zsl_seen": zsl_acc,
        "val_sem_pos_cos": te["sem_pos_cos"],
        "val_delta_r1_256": te["delta_r1"],
        "val_motion_sens": te["motion_sens"],
        "val_query_orth": te["q_orth"],
        "val_erank": erank,
    }


def run_dry_check(split_name: str, feature_dir: str):
    """Zero-GPU metadata integrity & leakage check across all 23 feature shards."""
    cfg = get_split_config(split_name)
    shard_files = sorted(glob.glob(os.path.join(feature_dir, "ntu_v2_shard_*.pt")))
    assert shard_files, f"No ntu_v2_shard_*.pt files in {feature_dir}"

    unseen_set = set(cfg["unseen"])
    num_classes = int(cfg["num_classes"])
    tr_cnt = te_cnt = val_seen_cnt = 0
    tr_classes, te_classes = set(), set()

    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds_tr = NTUZSLSplitDataset(
            shard_data=sd, split_name=split_name, split="train",
            require_skeleton_dir=False,
        )
        ds_te = NTUZSLSplitDataset(
            shard_data=sd, split_name=split_name, split="test",
            require_skeleton_dir=False,
        )
        ds_vs = NTUZSLSplitDataset(
            shard_data=sd, split_name=split_name, split="val_seen",
            require_skeleton_dir=False,
        )
        tr_cnt += len(ds_tr)
        te_cnt += len(ds_te)
        val_seen_cnt += len(ds_vs)
        tr_classes.update(ds_tr.actions)
        te_classes.update(ds_te.actions)
        del sd, ds_tr, ds_te, ds_vs

    # Hard zero-leakage assertions
    assert tr_classes.isdisjoint(unseen_set), f"LEAK: unseen classes in train: {tr_classes & unseen_set}"
    assert te_classes == unseen_set, f"Mismatch unseen classes in test: {te_classes ^ unseen_set}"
    assert max(tr_classes) < num_classes and max(te_classes) < num_classes
    assert len(tr_classes) == num_classes - len(unseen_set)

    unseen_names = [f"A{c+1:03d}:{NTU120_CLASSES[c]}" for c in cfg["unseen"]]
    print("=" * 76)
    print(f"[DRY-RUN PASS] Split: {split_name} ({cfg['dataset'].upper()} X-Sub)")
    print(f"  Seen Classes   : {len(tr_classes)} / {num_classes} (0 unseen classes in train)")
    print(f"  Unseen Classes : {len(te_classes)} -> {unseen_names}")
    print(f"  Seen Train Clips   : {tr_cnt:,}")
    print(f"  Unseen Test Clips  : {te_cnt:,}")
    print(f"  Val Seen Clips     : {val_seen_cnt:,} (test subjects, seen classes only)")
    print(f"  Zero-Leakage Check : PASS (0 unseen in train, 0 A>{num_classes} clips)")
    print("=" * 76)
    return tr_cnt, te_cnt


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Extended NTU Zero-Shot DS-GTA DDP Trainer")
    parser.add_argument("--split_name", type=str, required=True, choices=sorted(ZSL_SPLITS.keys()))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--window_size", type=int, default=20)
    parser.add_argument("--w_vis", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--vis_lr_mult", type=float, default=0.25)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr_warmup_epochs", type=int, default=10)
    parser.add_argument("--sem_warmup_epochs", type=int, default=15)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--feature_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--save_dir", type=str, default="/nashome/nurul/PGMT_Code/checkpoints/phase2/ds_gta_splits")
    parser.add_argument(
        "--text_cache_path",
        type=str,
        default="/nashome/nurul/PGMT_Code/checkpoints/phase1/ds_gta/siglip_ntu120_text_emb.pt",
        help="Read-only pre-cached SigLIP NTU-120 text embeddings (avoids touching hf_cache)",
    )
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--dry_run", action="store_true", help="Verify split counts & zero leakage on CPU and exit")
    args = parser.parse_args()

    cfg = get_split_config(args.split_name)

    if args.dry_run:
        run_dry_check(args.split_name, args.feature_dir)
        return

    local_rank = setup_distributed()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")

    checkpoint_dir = os.path.join(args.save_dir, args.split_name)

    # Identical Phase 1 DS-GTA loss weights
    loss_weights = {
        "ema_bb": 1.5,
        "ema_heads": 0.5,
        "vicreg": 0.5,
        "mamp": 1.5,
        "orth": 0.50,
        "sem": 1.0,
        "delta": 1.0,
        "geo_g": 0.6,
        "geo_p": 0.25,
    }

    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        if local_rank == 0:
            logger.error(f"[!] No ntu_v2_shard_*.pt files in {args.feature_dir}")
        cleanup_distributed()
        sys.exit(1)

    # Compute exact seen train clip count across shards so EMA cosine schedule is calibrated
    total_train_clips = 0
    for sf in shard_files:
        sd = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
        ds_tmp = NTUZSLSplitDataset(
            shard_data=sd, split_name=args.split_name, split="train",
            skeleton_dir=args.skeleton_dir, window_size=args.window_size,
            skeleton_only=True, augment=False, return_dual_views=False,
        )
        total_train_clips += len(ds_tmp)
        del sd, ds_tmp
    gc.collect()

    approx_steps_per_ep = max(1, math.ceil(total_train_clips / (args.batch_size * world_size)))
    total_steps = args.epochs * approx_steps_per_ep

    siglip_text_emb = None
    if local_rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger.info("=" * 84)
        logger.info(f"[*] Phase 2 Extended DS-GTA DDP Training: {args.split_name.upper()} ({cfg['dataset'].upper()} X-Sub)")
        logger.info(f"[*] Unseen Classes ({len(cfg['unseen'])}): {cfg['unseen']}")
        logger.info(
            f"[*] Seen Train Clips: {total_train_clips:,} | World: {world_size} | "
            f"Local BS: {args.batch_size} (Global {args.batch_size * world_size}) | ~{approx_steps_per_ep} steps/ep"
        )
        logger.info(
            f"[*] Epochs: {args.epochs} | W={args.window_size} (w_vis={args.w_vis}) | "
            f"LR: {args.lr} (Vis {args.vis_lr_mult}x)"
        )
        logger.info(f"[*] Loss Weights: {loss_weights}")
        logger.info(f"[*] Checkpoints: {checkpoint_dir}")
        logger.info("=" * 84)
        siglip_text_emb = load_cached_siglip_text_embeddings(device, cache_path=args.text_cache_path)
        logger.info(f"[*] Loaded cached SigLIP text embeddings (read-only): {tuple(siglip_text_emb.shape)}")

    model_raw = PGMTPhase1V3(
        vis_dim=1024, grid_tokens=36, window_size=args.window_size, stage1_pretraining=True
    ).to(device)
    model = DDP(model_raw, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    ema_teacher = KinematicEMATeacherV3(model.module).to(device)
    param_groups = build_param_groups(
        model.module, lr=args.lr, weight_decay=args.weight_decay, vis_lr_mult=args.vis_lr_mult
    )
    optimizer = optim.AdamW(param_groups)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: get_lr_lambda(ep, args.epochs, args.lr_warmup_epochs, min_lr_ratio=0.02),
    )

    start_epoch, global_step, best_val_knn = 0, 0, -1.0
    latest_path = os.path.join(checkpoint_dir, "latest.pth")
    if os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.module.load_state_dict(ckpt["model"], strict=False)
        if "ema_teacher" in ckpt:
            ema_teacher.load_state_dict(ckpt["ema_teacher"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", start_epoch * approx_steps_per_ep))
        best_val_knn = float(ckpt.get("best_val_knn", -1.0))
        if local_rank == 0:
            logger.info(f"[*] Resumed from {latest_path} -> Epoch {start_epoch + 1}/{args.epochs} (best={best_val_knn:.2f}%)")

    for epoch in range(start_epoch, args.epochs):
        sem_weight = get_sem_weight(epoch, warmup_epochs=args.sem_warmup_epochs, start_weight=0.3)
        cm_taper = get_cross_modal_taper(epoch, args.epochs, taper_start_frac=0.60, min_factor=0.55)
        cur_lr = optimizer.param_groups[0]["lr"]
        if local_rank == 0:
            logger.info(f"--- Epoch {epoch + 1}/{args.epochs} | LR: {cur_lr:.6f} | SemWt: {sem_weight:.2f} | CMTaper: {cm_taper:.2f} ---")

        epoch_shards = list(shard_files)
        random.Random(42 + epoch).shuffle(epoch_shards)

        ep_sums = {k: 0.0 for k in LOSS_KEYS}
        active_shards = 0
        ep_grad_norms = None

        for shard_file in epoch_shards:
            shard_data = torch.load(shard_file, map_location="cpu", weights_only=True, mmap=True)
            dataset = NTUZSLSplitDataset(
                shard_data=shard_data, split_name=args.split_name, split="train",
                skeleton_dir=args.skeleton_dir, window_size=args.window_size,
                augment=True, return_dual_views=True,
            )
            if len(dataset) == 0:
                del shard_data, dataset
                gc.collect()
                continue

            sampler = DistributedSampler(dataset, shuffle=True, drop_last=False)
            sampler.set_epoch(epoch)
            dataloader = DataLoader(
                dataset, batch_size=args.batch_size, sampler=sampler,
                num_workers=args.num_workers, pin_memory=True, drop_last=False,
            )

            shard_avgs, global_step, gn = train_shard(
                model=model, ema_teacher=ema_teacher, dataloader=dataloader, optimizer=optimizer,
                device=device, epoch=epoch, sem_weight=sem_weight, cm_taper=cm_taper,
                local_rank=local_rank, global_step=global_step, total_steps=total_steps,
                w_vis=args.w_vis, loss_weights=loss_weights,
            )
            for k in LOSS_KEYS:
                ep_sums[k] += shard_avgs[k]
            if gn is not None:
                ep_grad_norms = gn
            active_shards += 1

            del shard_data, dataset, dataloader, sampler
            gc.collect()

        scheduler.step()

        if local_rank == 0:
            denom = max(1, active_shards)
            avg = {k: v / denom for k, v in ep_sums.items()}
            sc_geo = torch.clamp(model.module.logit_scale_geo, 0.0, math.log(20.0)).exp().item()
            sc_sem = torch.clamp(model.module.logit_scale_sem, 0.0, math.log(20.0)).exp().item()
            sc_dlt = torch.clamp(model.module.logit_scale_delta, 0.0, math.log(20.0)).exp().item()
            sc_prt = torch.clamp(model.module.logit_scale_part, 0.0, math.log(20.0)).exp().item()
            logger.info(
                f"Epoch {epoch + 1}/{args.epochs} Complete | Tot: {avg['tot']:.4f} | "
                f"EMA_BB: {avg['ema_bb']:.4f} | EMA_G: {avg['ema_geo']:.4f} | EMA_S: {avg['ema_sem']:.4f} | "
                f"VIC: {avg['vicreg']:.4f} | MAMP: {avg['mamp']:.4f} | Orth: {avg['orth']:.4f} | "
                f"SemG: {avg['sem_g']:.4f} | Delta: {avg['delta']:.4f} | GeoG: {avg['geo_g']:.4f} | GeoP: {avg['geo_p']:.4f} | "
                f"Sc(G/S/D/P): {sc_geo:.1f}/{sc_sem:.1f}/{sc_dlt:.1f}/{sc_prt:.1f}"
            )
            if ep_grad_norms is not None:
                g_str = " | ".join(f"{k}:{v:.3f}" for k, v in ep_grad_norms.items())
                logger.info(f"[GradNorms Ep {epoch + 1}] {g_str}")

            val_metrics = None
            if ((epoch + 1) % args.val_every == 0) or (epoch + 1 == args.epochs):
                val_metrics = run_split_validation_probe(
                    model_raw=model.module, shard_file=shard_files[0], skeleton_dir=args.skeleton_dir,
                    split_name=args.split_name, window_size=args.window_size,
                    device=device, siglip_text_emb=siglip_text_emb,
                )
                logger.info(
                    f"[VAL Ep {epoch + 1}] "
                    f"1-NN(BB): {val_metrics['val_knn_backbone']:.2f}% | "
                    f"1-NN(Temp6): {val_metrics['val_knn_temp6']:.2f}% | "
                    f"1-NN(Fused): {val_metrics['val_knn_fused']:.2f}% | "
                    f"ZSL_Seen: {val_metrics['val_zsl_seen']:.2f}% | "
                    f"SemPosCos: {val_metrics['val_sem_pos_cos']:.3f} | "
                    f"DeltaR@1: {val_metrics['val_delta_r1_256']:.1f}% | "
                    f"MotSens: {val_metrics['val_motion_sens']:.4f} | "
                    f"QOrth: {val_metrics['val_query_orth']:.3f} | "
                    f"eRank: {val_metrics['val_erank']:.1f}"
                )

            ckpt_state = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "split_name": args.split_name,
                "dataset": cfg["dataset"],
                "protocol": cfg["protocol"],
                "unseen_classes": cfg["unseen"],
                "window_size": args.window_size,
                "best_val_knn": best_val_knn,
                "model": get_trainable_state_dict(model.module),
                "ema_teacher": ema_teacher.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "metrics": avg,
                "val_metrics": val_metrics,
            }

            if val_metrics is not None and val_metrics["val_knn_temp6"] > best_val_knn:
                best_val_knn = val_metrics["val_knn_temp6"]
                ckpt_state["best_val_knn"] = best_val_knn
                best_path = os.path.join(checkpoint_dir, "best_val.pth")
                tmp_best = best_path + ".tmp"
                torch.save(ckpt_state, tmp_best)
                os.replace(tmp_best, best_path)
                logger.info(f"[*] New Best Validation Temp6 1-NN ({best_val_knn:.2f}%) -> saved {best_path}")

            tmp_latest = latest_path + ".tmp"
            torch.save(ckpt_state, tmp_latest)
            os.replace(tmp_latest, latest_path)

            if ((epoch + 1) % args.save_every == 0) or (epoch + 1 == args.epochs):
                ep_path = os.path.join(checkpoint_dir, f"epoch_{epoch + 1}.pth")
                torch.save(ckpt_state, ep_path)
                logger.info(f"[*] Saved checkpoint: {ep_path}")

        dist.barrier()

    cleanup_distributed()


if __name__ == "__main__":
    main()
