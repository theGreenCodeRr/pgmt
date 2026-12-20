#!/usr/bin/env python3
"""
Parallel X-Set Read-Only Frozen Linear Probe Ceiling Check on imawaka (DS-GTA V3 EMA Learner).
Imports exact helper functions from phase1/eval/eval_lp_ceiling.py without modifying it.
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

import torch

from phase1.eval.eval_lp_ceiling import (
    BASE_DIR,
    extract_frozen_features,
    load_v3_ema_learner,
    make_group_disjoint_split,
    run_base1024_lp,
    run_bn_linear_probe,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)
logging.getLogger("phase1.dataset").setLevel(logging.WARNING)


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    feat_dir = "/tmp/feature_cache"
    skel_dir = "/tmp/skeleton_cache"
    shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        feat_dir = os.path.join(BASE_DIR, "offline_features/ntu")
        shard_files = sorted(glob.glob(os.path.join(feat_dir, "ntu_v2_shard_*.pt")))

    logger.info("=" * 104)
    logger.info(" READ-ONLY FROZEN LINEAR PROBE CEILING CHECK — X-SET (DS-GTA V3 EMA LEARNER, ZERO RETRAINING)")
    logger.info(f" Node={os.uname().nodename} | GPU={torch.cuda.get_device_name(0)} | Shards={len(shard_files)} ({feat_dir})")
    logger.info(" Protocol: 100% Frozen Backbone/Heads + Train-Only BN1d + Single nn.Linear(D,120) + Setup-Disjoint Train Val")
    logger.info("=" * 104)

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

    ref_acc = 80.86
    ckpts = [
        ("epoch_100.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/epoch_100.pth")),
        ("epoch_150.pth", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/epoch_150.pth")),
        ("best_val.pth (Ep165)", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/best_val.pth")),
        ("latest.pth (Ep200)", os.path.join(BASE_DIR, "checkpoints/phase1/ds_gta/xset_zsl0/latest.pth")),
    ]

    summary_rows = []
    for ck_label, ck_path in ckpts:
        t_ck = time.perf_counter()
        learner, win, ep = load_v3_ema_learner(ck_path)
        learner = learner.to(device).eval()

        tr = extract_frozen_features(learner, shard_files, skel_dir, "xset", "train", win, device)
        te = extract_frozen_features(learner, shard_files, skel_dir, "xset", "test", win, device)
        del learner
        torch.cuda.empty_cache()

        sub_idx, val_idx, n_vg, n_tg = make_group_disjoint_split(tr["groups"], val_frac=0.15, seed=12345)
        logger.info(
            f"\n--- XSET | {ck_label} (Ep={ep}) | Train={len(tr['y']):,d}, Test={len(te['y']):,d} "
            f"| Train-Only Disjoint Val={len(val_idx):,d} ({n_vg}/{n_tg} setups) | Extract={time.perf_counter()-t_ck:.1f}s ---"
        )

        t1, t5 = run_base1024_lp(tr["bb_norm"], tr["y"], te["bb_norm"], te["y"], device)
        logger.info(f"  [Base1024 (1024-D)              ] Top-1={t1:6.2f}% | Top-5={t5:6.2f}% | Δ vs Ref={t1-ref_acc:+6.2f}%")
        summary_rows.append(("XSET", ck_label, "Base1024 (1024-D)", t1, t5, t1 - ref_acc))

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
            summary_rows.append(("XSET", ck_label, r_name, t1, t5, t1 - ref_acc))
            del X_tr_r, X_te_r
            gc.collect()

        del tr, te
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("\n" + "=" * 104)
    logger.info(" CONSOLIDATED X-SET FROZEN LINEAR PROBE CEILING SUMMARY")
    logger.info("=" * 104)
    logger.info(f"  {'Split':5s} | {'Checkpoint':21s} | {'Readout':30s} | {'Top-1':>7s} | {'Top-5':>7s} | {'Δ vs Ref':>8s}")
    logger.info("  " + "-" * 94)
    for sp, ck, rn, t1, t5, d in summary_rows:
        logger.info(f"  {sp:5s} | {ck:21s} | {rn:30s} | {t1:6.2f}% | {t5:6.2f}% | {d:+7.2f}%")
    logger.info(f"\n[*] Complete in {(time.perf_counter()-t0)/60.0:.1f} min")


if __name__ == "__main__":
    main()
