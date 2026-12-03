import os
import sys
import gc
import glob
import argparse
import logging

os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from dataset_split_v2 import NTURGBD_Phase1V2Dataset
from pgmt_split_architecture_v2 import PGMTPhase1V2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_model_weights(checkpoint_path: str, window_size_override: int = None, use_ema: bool = False):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    win_size = int(window_size_override or ckpt.get("window_size", 16))
    model = PGMTPhase1V2(vis_dim=1024, grid_tokens=36, window_size=win_size, stage1_pretraining=True)

    state_dict = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    clean = {}
    for k, v in state_dict.items():
        clean_k = k.replace("_orig_mod.", "", 1).replace("module.", "", 1)
        clean[clean_k] = v
    missing, unexpected = model.load_state_dict(clean, strict=False)
    logger.info(
        f"[*] Loaded {checkpoint_path} (W={win_size}, missing={len(missing)}, unexpected={len(unexpected)})"
    )

    if use_ema and isinstance(ckpt, dict) and "ema_teacher" in ckpt:
        ema_sd = ckpt["ema_teacher"]
        ema_missing, ema_unexp = model.load_state_dict(ema_sd, strict=False)
        logger.info(
            f"[*] Overlaid EMA teacher backbone weights (missing={len(ema_missing)}, unexpected={len(ema_unexp)})"
        )

    return model, win_size


@torch.inference_mode()
def extract_skeleton_embeddings(model, dataloader, device):
    model.eval()
    bb_list, geo_list, sem_list, fused_list, label_list = [], [], [], [], []

    for batch in tqdm(dataloader, desc="Encoding Skeletons", leave=False, ascii=True):
        kin = batch["kinematic_streams"].to(device, non_blocking=True)
        smask = batch["subject_mask"].to(device, non_blocking=True)
        B, T = kin.shape[:2]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
            q_geo, q_sem, q_graph = model.encode_kinematics(kin, subject_mask=smask, return_backbone=True)
            # Match training frame-level normalization before temporal mean-pooling
            geo_t = F.normalize(torch.nan_to_num(q_geo.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)
            sem_t = F.normalize(torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)
            bb_t = F.normalize(torch.nan_to_num(q_graph.mean(dim=2).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)

        geo_feat = F.normalize(geo_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)
        sem_feat = F.normalize(sem_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)
        bb_feat = F.normalize(bb_t.mean(dim=1), p=2, dim=-1, eps=1e-8)
        fused_feat = F.normalize(torch.cat([geo_feat, sem_feat], dim=-1), p=2, dim=-1, eps=1e-8)

        bb_list.append(bb_feat.cpu())
        geo_list.append(geo_feat.cpu())
        sem_list.append(sem_feat.cpu())
        fused_list.append(fused_feat.cpu())
        label_list.append(batch["action_label"])

    if not label_list:
        empty = torch.empty(0)
        return empty, empty, empty, empty, empty

    return (
        torch.cat(bb_list, dim=0),
        torch.cat(geo_list, dim=0),
        torch.cat(sem_list, dim=0),
        torch.cat(fused_list, dim=0),
        torch.cat(label_list, dim=0),
    )


@torch.inference_mode()
def evaluate_knn(train_x, train_y, test_x, test_y, device, k=1, batch_size=1024, tag="Fused"):
    train_x = train_x.to(device)
    train_y = train_y.to(device)
    test_y = test_y.to(device)

    preds = []
    for i in range(0, test_x.shape[0], batch_size):
        tb = test_x[i:i + batch_size].to(device)
        sim = torch.matmul(tb, train_x.T)
        _, topk_idx = sim.topk(k, dim=1)
        topk_y = train_y[topk_idx]
        if k == 1:
            bp = topk_y.squeeze(1)
        else:
            bp, _ = torch.mode(topk_y, dim=1)
        preds.append(bp)

    preds = torch.cat(preds, dim=0)
    acc = (preds == test_y).float().mean().item() * 100.0
    logger.info(f"[+] [{tag:<8}] {k}-NN Accuracy: {acc:.2f}%")
    return acc


def evaluate_linear_probe(train_x, train_y, test_x, test_y, device, epochs=100, tag="Fused"):
    embed_dim = train_x.shape[1]
    classifier = nn.Linear(embed_dim, 120).to(device)
    nn.init.zeros_(classifier.weight)
    nn.init.zeros_(classifier.bias)

    optimizer = optim.AdamW(classifier.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=2048, shuffle=True, pin_memory=True)
    test_x = test_x.to(device)
    test_y = test_y.to(device)

    classifier.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(classifier(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    classifier.eval()
    with torch.inference_mode():
        acc = (classifier(test_x).argmax(dim=1) == test_y).float().mean().item() * 100.0
    logger.info(f"[+] [{tag:<8}] Linear Probe Accuracy ({epochs} ep): {acc:.2f}%")
    return acc


def main():
    parser = argparse.ArgumentParser(description="PGMT Phase 1 v2 Fast Inductive Evaluation (k-NN & Linear Probe)")
    parser.add_argument("--protocol", type=str, required=True, choices=["xsub", "xset"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--use_ema", action="store_true", help="Evaluate EMA teacher backbone weights if present in checkpoint")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--linear_epochs", type=int, default=100)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(f"[*] Phase 1 v2 Inductive Eval ({args.protocol.upper()}) on {device} (skeleton_only=True fast mmap)")

    model, win_size = load_model_weights(args.checkpoint, args.window_size, use_ema=args.use_ema)
    model = model.to(device)

    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        logger.error(f"[!] No ntu_v2_shard_*.pt files in {args.feature_dir}")
        sys.exit(1)

    tr_bb, tr_geo, tr_sem, tr_fus, tr_y = [], [], [], [], []
    te_bb, te_geo, te_sem, te_fus, te_y = [], [], [], [], []

    for sf in shard_files:
        shard_data = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)

        tr_ds = NTURGBD_Phase1V2Dataset(
            shard_data=shard_data, skeleton_dir=args.skeleton_dir,
            protocol=args.protocol, split="train", zsl_classes=0,
            window_size=win_size, skeleton_only=True, augment=False, return_dual_views=False,
        )
        if len(tr_ds) > 0:
            tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            bb, g, s, f, y = extract_skeleton_embeddings(model, tr_loader, device)
            tr_bb.append(bb); tr_geo.append(g); tr_sem.append(s); tr_fus.append(f); tr_y.append(y)

        te_ds = NTURGBD_Phase1V2Dataset(
            shard_data=shard_data, skeleton_dir=args.skeleton_dir,
            protocol=args.protocol, split="test", zsl_classes=0,
            window_size=win_size, skeleton_only=True, augment=False, return_dual_views=False,
        )
        if len(te_ds) > 0:
            te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            bb, g, s, f, y = extract_skeleton_embeddings(model, te_loader, device)
            te_bb.append(bb); te_geo.append(g); te_sem.append(s); te_fus.append(f); te_y.append(y)

        del shard_data, tr_ds, te_ds
        gc.collect()

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    y_tr = torch.cat(tr_y, dim=0)
    y_te = torch.cat(te_y, dim=0)
    logger.info(f"[*] Aggregation Complete ({args.protocol.upper()}). Train: {y_tr.shape[0]} | Test: {y_te.shape[0]}")

    for tag, tr_list, te_list in [
        ("Backbone", tr_bb, te_bb),
        ("Fused", tr_fus, te_fus),
        ("Geo", tr_geo, te_geo),
        ("Sem", tr_sem, te_sem),
    ]:
        X_tr = torch.cat(tr_list, dim=0)
        X_te = torch.cat(te_list, dim=0)
        evaluate_knn(X_tr, y_tr, X_te, y_te, device, k=1, tag=tag)
        evaluate_knn(X_tr, y_tr, X_te, y_te, device, k=5, tag=tag)
        evaluate_linear_probe(X_tr, y_tr, X_te, y_te, device, epochs=args.linear_epochs, tag=tag)


if __name__ == "__main__":
    main()
