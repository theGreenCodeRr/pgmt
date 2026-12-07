import os
import sys
import gc
import glob
import argparse
import logging

os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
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
        ema_missing, ema_unexp = model.load_state_dict(ckpt["ema_teacher"], strict=False)
        logger.info(
            f"[*] Overlaid EMA teacher backbone weights (missing={len(ema_missing)}, unexpected={len(ema_unexp)})"
        )
    return model, win_size


@torch.inference_mode()
def compute_chunked_retrieval(query_pool, target_pool, topk=(1, 5, 10), chunk_size=2048, device="cuda"):
    """
    Memory-safe bidirectional Top-K cross-modal instance retrieval across large galleries (51k-114k).
    Computes Top-1/Top-5/Top-10 recall and exact positive vs. negative cosine similarity separation.
    """
    q = query_pool.to(device)
    t = target_pool.to(device)
    N = q.shape[0]
    max_k = max(topk)

    correct = {k: 0 for k in topk}
    pos_sum = 0.0
    neg_sum = 0.0

    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        sim = torch.matmul(q[i:end], t.T)  # (chunk, N)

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
    margin = pos_avg - neg_avg
    return acc, pos_avg, neg_avg, margin


def main():
    parser = argparse.ArgumentParser(description="PGMT Phase 1 v2 Cross-Modal Instance Retrieval (Skeleton <-> RGB)")
    parser.add_argument("--protocol", type=str, required=True, choices=["all", "xsub", "xset"])
    parser.add_argument("--split", type=str, required=True, choices=["all", "train", "test"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--chunk_size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_ema", action="store_true", help="Overlay EMA teacher backbone weights if present")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info(
        f"[*] Phase 1 v2 Cross-Modal Instance Retrieval ({args.protocol.upper()} | {args.split.upper()}) on {device}"
    )

    model, win_size = load_model_weights(args.checkpoint, args.window_size, use_ema=args.use_ema)
    model = model.to(device).eval()

    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        logger.error(f"[!] No ntu_v2_shard_*.pt files in {args.feature_dir}")
        sys.exit(1)

    g_geo_list, v_geo_list = [], []
    g_sem_list, v_sem_list = [], []

    with torch.inference_mode():
        for sf in shard_files:
            shard_data = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
            ds = NTURGBD_Phase1V2Dataset(
                shard_data=shard_data,
                skeleton_dir=args.skeleton_dir,
                protocol=args.protocol,
                split=args.split,
                zsl_classes=0,
                window_size=win_size,
                skeleton_only=False,
                augment=False,
                return_dual_views=False,
            )
            if len(ds) == 0:
                del shard_data, ds
                continue

            loader = DataLoader(
                ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
            )
            for batch in tqdm(loader, desc=os.path.basename(sf), leave=False, ascii=True):
                B, T = batch["kinematic_streams"].shape[:2]
                batch_gpu = {
                    k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
                    for k, v in batch.items()
                }
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    out = model(batch_gpu, run_ssl_heavy=False)

                # Clip-level L2-normalized pooling matching train_phase1_v2.py
                gg = F.normalize(out["info_nce_graph_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
                vg = F.normalize(out["info_nce_visual_geo"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
                gs = F.normalize(out["info_nce_graph_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)
                vs = F.normalize(out["info_nce_visual_sem"].view(B, T, -1).mean(dim=1).float(), p=2, dim=-1, eps=1e-8)

                g_geo_list.append(gg.cpu())
                v_geo_list.append(vg.cpu())
                g_sem_list.append(gs.cpu())
                v_sem_list.append(vs.cpu())

            del shard_data, ds
            gc.collect()

    g_geo = torch.cat(g_geo_list, dim=0)
    v_geo = torch.cat(v_geo_list, dim=0)
    g_sem = torch.cat(g_sem_list, dim=0)
    v_sem = torch.cat(v_sem_list, dim=0)
    g_fus = F.normalize(torch.cat([g_geo, g_sem], dim=-1), p=2, dim=-1, eps=1e-8)
    v_fus = F.normalize(torch.cat([v_geo, v_sem], dim=-1), p=2, dim=-1, eps=1e-8)

    N = g_geo.shape[0]
    logger.info("=" * 78)
    logger.info(
        f" PHASE 1 V2 CROSS-MODAL INSTANCE RETRIEVAL ({args.protocol.upper()} | {args.split.upper()} | N={N})"
    )
    logger.info("=" * 78)

    for tag, g_pool, v_pool in [("Geo", g_geo, v_geo), ("Sem", g_sem, v_sem), ("Fused", g_fus, v_fus)]:
        g2v_acc, g2v_pos, g2v_neg, g2v_m = compute_chunked_retrieval(
            g_pool, v_pool, topk=(1, 5, 10), chunk_size=args.chunk_size, device=device
        )
        v2g_acc, v2g_pos, v2g_neg, v2g_m = compute_chunked_retrieval(
            v_pool, g_pool, topk=(1, 5, 10), chunk_size=args.chunk_size, device=device
        )
        logger.info(
            f"  [{tag:<5}] Skeleton->RGB | Top-1: {g2v_acc[1]:6.2f}% | Top-5: {g2v_acc[5]:6.2f}% | "
            f"Top-10: {g2v_acc[10]:6.2f}% | Pos/Neg: {g2v_pos:.4f}/{g2v_neg:.4f} (Margin: +{g2v_m:.4f})"
        )
        logger.info(
            f"  [{tag:<5}] RGB->Skeleton | Top-1: {v2g_acc[1]:6.2f}% | Top-5: {v2g_acc[5]:6.2f}% | "
            f"Top-10: {v2g_acc[10]:6.2f}% | Pos/Neg: {v2g_pos:.4f}/{v2g_neg:.4f} (Margin: +{v2g_m:.4f})"
        )
    logger.info("=" * 78)


if __name__ == "__main__":
    main()
