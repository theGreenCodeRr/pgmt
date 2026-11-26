import os
import sys
import gc
import glob
import math
import random
import argparse
import logging

import torch
import torch.nn.functional as F
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from dataset_split_v2 import NTURGBD_Phase1V2Dataset
from pgmt_split_architecture_v2 import PGMTPhase1V2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def setup_distributed():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


class GatherLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        output = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(output, x.contiguous())
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        all_gradients = torch.stack(grads)
        dist.all_reduce(all_gradients)
        return all_gradients[dist.get_rank()]


def gather_features(features: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        return torch.cat(GatherLayer.apply(features), dim=0)
    return features


def dual_level_infonce_loss(features_a: torch.Tensor, features_b: torch.Tensor, logit_scale: torch.Tensor, T: int):
    """
    Computes combined Clip-Level + Same-Video-Masked Frame-Level InfoNCE:
    - Clip-level (B, D): aligns video-averaged kinematics to video-averaged visual features
      (directly matches k-NN / Linear Probe / Zero-Shot pooling).
    - Frame-level (B*T, D): aligns frame t's kinematics to frame t's visual patches for sharp
      temporal grounding (Phase 2 LLM cross-attention), while MASKING OUT the other T-1 frames
      of the same video so they are NEVER falsely pushed apart as negatives!
    """
    BT, D = features_a.shape
    B = BT // T
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    scale = logit_scale.float()

    # ---------------------------------------------------------
    # 1. Clip-Level InfoNCE (B, D)
    # ---------------------------------------------------------
    clip_a = F.normalize(features_a.view(B, T, D).mean(dim=1), p=2, dim=-1, eps=1e-8)
    clip_b = F.normalize(features_b.view(B, T, D).mean(dim=1), p=2, dim=-1, eps=1e-8)

    g_clip_a = gather_features(clip_a)
    g_clip_b = gather_features(clip_b)

    clip_labels = torch.arange(B, device=features_a.device) + (rank * B)
    clip_logits_a = torch.matmul(clip_a, g_clip_b.T) * scale
    clip_logits_b = torch.matmul(clip_b, g_clip_a.T) * scale
    loss_clip = 0.5 * (
        F.cross_entropy(clip_logits_a, clip_labels)
        + F.cross_entropy(clip_logits_b, clip_labels)
    )

    # ---------------------------------------------------------
    # 2. Same-Video-Masked Frame-Level InfoNCE (B*T, D)
    # ---------------------------------------------------------
    g_frame_a = gather_features(features_a)
    g_frame_b = gather_features(features_b)

    frame_logits_a = torch.matmul(features_a, g_frame_b.T) * scale  # (BT, W*BT)
    frame_logits_b = torch.matmul(features_b, g_frame_a.T) * scale  # (BT, W*BT)

    local_idx = torch.arange(BT, device=features_a.device) + (rank * BT)
    global_idx = torch.arange(world_size * BT, device=features_a.device)

    # Same video iff (idx // T) matches, but exclude the true positive diagonal (idx == idx)
    local_vid = local_idx // T                      # (BT,)
    global_vid = global_idx // T                    # (W*BT,)
    same_vid_diff_frame = (local_vid.unsqueeze(1) == global_vid.unsqueeze(0)) & (
        local_idx.unsqueeze(1) != global_idx.unsqueeze(0)
    )

    frame_logits_a = frame_logits_a.masked_fill(same_vid_diff_frame, -1e9)
    frame_logits_b = frame_logits_b.masked_fill(same_vid_diff_frame, -1e9)

    loss_frame = 0.5 * (
        F.cross_entropy(frame_logits_a, local_idx)
        + F.cross_entropy(frame_logits_b, local_idx)
    )

    return 0.5 * loss_clip + 0.5 * loss_frame


def get_trainable_state_dict(model):
    trainable_names = {k for k, v in model.named_parameters() if v.requires_grad}
    full_state = model.state_dict()
    return {k: full_state[k] for k in trainable_names}


def get_sem_weight(epoch: int, warmup_epochs: int = 15, start_weight: float = 0.2) -> float:
    """
    Smooth semantic anchor ramp: starts at 0.2 on Epoch 1 (so semantic head learns immediately
    on the clean v2 SigLIP targets without destabilizing early geometric training) and ramps
    linearly to 1.0 over `warmup_epochs`.
    """
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return 1.0
    return start_weight + (1.0 - start_weight) * (epoch / float(warmup_epochs))


def get_lr_lambda(epoch: int, total_epochs: int, lr_warmup_epochs: int = 5, min_lr_ratio: float = 0.03):
    if epoch < lr_warmup_epochs:
        return float(epoch + 1) / float(max(1, lr_warmup_epochs))
    progress = float(epoch - lr_warmup_epochs) / float(max(1, total_epochs - lr_warmup_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def train_shard(model, dataloader, optimizer, device, epoch, sem_weight, local_rank):
    model.train()
    total_geo = 0.0
    total_sem = 0.0
    num_steps = 0

    pbar = tqdm(
        dataloader,
        desc=f"  Ep {epoch + 1}",
        disable=(local_rank != 0),
        leave=False,
        ascii=True,
        mininterval=20.0,
        file=sys.stdout,
    )

    for batch in pbar:
        T = batch["siglip_grid"].shape[1]
        input_dict = {
            "siglip_grid": batch["siglip_grid"].to(device, non_blocking=True),
            "dinov2_grid": batch["dinov2_grid"].to(device, non_blocking=True),
            "siglip_joints": batch["siglip_joints"].to(device, non_blocking=True),
            "dinov2_joints": batch["dinov2_joints"].to(device, non_blocking=True),
            "siglip_global": batch["siglip_global"].to(device, non_blocking=True),
            "valid_subjects": batch["valid_subjects"].to(device, non_blocking=True),
            "kinematic_streams": batch["kinematic_streams"].to(device, non_blocking=True),
        }

        optimizer.zero_grad(set_to_none=True)

        try:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                outputs = model(input_dict)
                loss_geo = dual_level_infonce_loss(
                    outputs["info_nce_visual_geo"],
                    outputs["info_nce_graph_geo"],
                    outputs["logit_scale_geo"],
                    T=T,
                )
                loss_sem = dual_level_infonce_loss(
                    outputs["info_nce_visual_sem"],
                    outputs["info_nce_graph_sem"],
                    outputs["logit_scale_sem"],
                    T=T,
                )
                loss = loss_geo + (sem_weight * loss_sem)

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.error(f"[!] FATAL: NaN/Inf grad_norm on Rank {local_rank}. Stopping job.")
                cleanup_distributed()
                sys.exit(1)

            optimizer.step()

        except RuntimeError as e:
            if "FATAL EXPLOSION" in str(e):
                logger.error(f"\n[!] DIAGNOSTIC TRIGGERED on Rank {local_rank}:\n{e}\n")
                cleanup_distributed()
                sys.exit(1)
            raise

        total_geo += loss_geo.item()
        total_sem += loss_sem.item()
        num_steps += 1

        if local_rank == 0:
            pbar.set_postfix(
                Geo=f"{loss_geo.item():.3f}",
                Sem=f"{loss_sem.item():.3f}",
                SemWt=f"{sem_weight:.2f}",
                refresh=False,
            )

    denom = max(1, num_steps)
    return total_geo / denom, total_sem / denom


def main():
    parser = argparse.ArgumentParser(description="PGMT Phase 1 v2 DDP Trainer (Unified Full & Split Protocols)")
    parser.add_argument("--protocol", type=str, default="all", choices=["all", "xsub", "xset"])
    parser.add_argument("--zsl_classes", type=int, default=0, choices=[0, 10, 24])
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=128, help="Local batch size per GPU (128 x T=6 matches old 256 x T=3 VRAM)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr_warmup_epochs", type=int, default=5)
    parser.add_argument("--sem_warmup_epochs", type=int, default=15)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--feature_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--save_dir", type=str, default="/nashome/nurul/PGMT_Code/checkpoints_phase1_v2")
    parser.add_argument("--save_every", type=int, default=5, help="Save numbered checkpoint every N epochs (always saves latest.pth)")
    parser.add_argument("--no_center_skeleton", action="store_true")
    parser.add_argument("--no_filter_ghost_bodies", action="store_true")
    args = parser.parse_args()

    local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    split_mode = "all" if args.protocol == "all" else "train"
    run_name = f"{args.protocol}_zsl{args.zsl_classes}"
    checkpoint_dir = os.path.join(args.save_dir, run_name)

    if local_rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger.info("=" * 70)
        logger.info(
            f"[*] PGMT Phase 1 v2 DDP Training: {run_name.upper()} | Split: {split_mode.upper()} | "
            f"Epochs: {args.epochs} | Local BS: {args.batch_size} | LR: {args.lr}"
        )
        logger.info(
            f"[*] Features: {args.feature_dir} | Skeletons: {args.skeleton_dir} | "
            f"CenterSkel: {not args.no_center_skeleton} | GhostFilter: {not args.no_filter_ghost_bodies}"
        )
        logger.info(f"[*] Checkpoints: {checkpoint_dir}")
        logger.info("=" * 70)

    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        if local_rank == 0:
            logger.error(f"[!] No ntu_v2_shard_*.pt files found in {args.feature_dir}")
        cleanup_distributed()
        sys.exit(1)

    model = PGMTPhase1V2(vis_dim=1024, grid_tokens=36, stage1_pretraining=True).to(device)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    model.module.register_nan_hooks()

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: get_lr_lambda(ep, args.epochs, args.lr_warmup_epochs, min_lr_ratio=0.03),
    )

    # Auto-resume from latest.pth or highest epoch_*.pth
    start_epoch = 0
    latest_path = os.path.join(checkpoint_dir, "latest.pth")
    resume_path = None
    if os.path.exists(latest_path):
        resume_path = latest_path
    else:
        existing = glob.glob(os.path.join(checkpoint_dir, "epoch_*.pth"))
        if existing:
            best_ep = max(int(os.path.basename(f).split("_")[1].split(".")[0]) for f in existing)
            resume_path = os.path.join(checkpoint_dir, f"epoch_{best_ep}.pth")

    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.module.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        if local_rank == 0:
            logger.info(f"[*] Resumed from {resume_path} -> starting at Epoch {start_epoch + 1}/{args.epochs}")

    for epoch in range(start_epoch, args.epochs):
        sem_weight = get_sem_weight(epoch, warmup_epochs=args.sem_warmup_epochs, start_weight=0.2)
        cur_lr = optimizer.param_groups[0]["lr"]
        if local_rank == 0:
            logger.info(f"--- Epoch {epoch + 1}/{args.epochs} | LR: {cur_lr:.6f} | SemWt: {sem_weight:.2f} ---")

        # Deterministically shuffle shard order per epoch (identical across all DDP ranks)
        epoch_shards = list(shard_files)
        random.Random(42 + epoch).shuffle(epoch_shards)

        epoch_geo = 0.0
        epoch_sem = 0.0
        active_shards = 0

        for shard_file in epoch_shards:
            # mmap=True loads metadata in ~1-5s; OS page cache streams accessed slices cleanly
            shard_data = torch.load(shard_file, map_location="cpu", weights_only=True, mmap=True)

            dataset = NTURGBD_Phase1V2Dataset(
                shard_data=shard_data,
                skeleton_dir=args.skeleton_dir,
                protocol=args.protocol,
                split=split_mode,
                zsl_classes=args.zsl_classes,
                center_skeleton=not args.no_center_skeleton,
                filter_ghost_bodies=not args.no_filter_ghost_bodies,
            )

            if len(dataset) == 0:
                del shard_data, dataset
                gc.collect()
                continue

            sampler = DistributedSampler(dataset, shuffle=True, drop_last=True)
            sampler.set_epoch(epoch)

            dataloader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=True,
            )

            if len(dataloader) == 0:
                del shard_data, dataset, dataloader, sampler
                gc.collect()
                continue

            shard_geo, shard_sem = train_shard(
                model, dataloader, optimizer, device, epoch, sem_weight, local_rank
            )
            epoch_geo += shard_geo
            epoch_sem += shard_sem
            active_shards += 1

            del shard_data, dataset, dataloader, sampler
            gc.collect()

        scheduler.step()

        if local_rank == 0:
            avg_geo = epoch_geo / max(1, active_shards)
            avg_sem = epoch_sem / max(1, active_shards)
            total_avg = avg_geo + sem_weight * avg_sem
            logger.info(
                f"Epoch {epoch + 1}/{args.epochs} Complete | "
                f"GeoLoss: {avg_geo:.4f} | SemLoss: {avg_sem:.4f} | WeightedTotal: {total_avg:.4f}"
            )

            ckpt_state = {
                "epoch": epoch + 1,
                "protocol": args.protocol,
                "zsl_classes": args.zsl_classes,
                "model": get_trainable_state_dict(model.module),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "metrics": {"geo_loss": avg_geo, "sem_loss": avg_sem, "sem_weight": sem_weight},
            }

            # Atomic save for latest.pth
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
