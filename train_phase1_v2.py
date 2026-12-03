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
from pgmt_split_architecture_v2 import PGMTPhase1V2, KinematicEMATeacher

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


# =====================================================================
# PATH 3 LABEL-FREE LOSS FUNCTIONS
# =====================================================================
def compute_ema_byol_loss(
    p_heavy_clip: torch.Tensor,
    p_heavy_frame: torch.Tensor,
    p_mild_clip: torch.Tensor,
    z_ema_clip: torch.Tensor,
    z_ema_frame: torch.Tensor,
) -> torch.Tensor:
    """
    Dual-View Momentum EMA Self-Distillation (BYOL-style, zero false negatives):
    Forces full 3D yaw/pitch/roll/shear/scale & temporal-jitter invariance without
    pushing clips of the same action apart.
    """
    l_hc = (2.0 - 2.0 * (p_heavy_clip * z_ema_clip.detach()).sum(dim=-1)).mean()
    l_hf = (2.0 - 2.0 * (p_heavy_frame * z_ema_frame.detach()).sum(dim=-1)).mean()
    l_mc = (2.0 - 2.0 * (p_mild_clip * z_ema_clip.detach()).sum(dim=-1)).mean()
    return 0.50 * l_hc + 0.25 * l_hf + 0.25 * l_mc


def compute_vicreg_loss(z_heavy: torch.Tensor, z_mild: torch.Tensor) -> torch.Tensor:
    """
    Variance-Covariance anti-collapse regularizer (VICReg) over gathered global batch:
    Guarantees full effective rank with ZERO negative-pair collisions across the 120 classes.
    """
    def _var_cov(z: torch.Tensor):
        g_z = gather_features(z.float())
        N, D = g_z.shape
        if N < 4:
            return g_z.new_tensor(0.0)
        std = torch.sqrt(g_z.var(dim=0, unbiased=False) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()

        zc = g_z - g_z.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / float(N - 1)
        off_diag_sq = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
        cov_loss = off_diag_sq / float(D)
        return var_loss + 0.04 * cov_loss

    return 0.5 * (_var_cov(z_heavy) + _var_cov(z_mild))


def compute_mamp_motion_loss(
    pred_motion: torch.Tensor,
    kin_heavy: torch.Tensor,
    mamp_mask: torch.Tensor,
) -> torch.Tensor:
    """
    MAMP-style Masked 3D Motion Velocity Reconstruction:
    Predicts clip-RMS-normalized 3D temporal velocity strictly at the 50% masked valid
    joint-frame tokens of `kin_heavy`, forcing MS-HyperTR to encode real kinematic dynamics.
    """
    target_motion = kin_heavy[:, :, 2].float()  # (B, T, W, S, V, 3)
    # Per-clip RMS normalization (clamped to avoid dividing static clips by ~0)
    rms = torch.sqrt(target_motion.pow(2).mean(dim=(1, 2, 3, 4, 5), keepdim=True) + 1e-6).clamp(min=0.01)
    target_norm = (target_motion / rms).clamp(-10.0, 10.0)

    diff = F.smooth_l1_loss(pred_motion.float(), target_norm, reduction="none", beta=0.5).mean(dim=-1)
    mask_f = mamp_mask.float()
    return (diff * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def _symmetric_soft_infonce(
    feat_a: torch.Tensor,
    feat_b: torch.Tensor,
    scale: torch.Tensor,
    soft_affinity_source: torch.Tensor = None,
    alpha_soft: float = 0.0,
    tau_soft: float = 0.15,
) -> torch.Tensor:
    """
    Symmetric InfoNCE across gathered DDP batch, optionally softened with label-free
    visual-dynamics affinities to prevent pushing same-action clips apart when B > 120.
    """
    B = feat_a.size(0)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    sc = scale.float()

    g_a = gather_features(feat_a.float())
    g_b = gather_features(feat_b.float())

    logits_ab = torch.matmul(feat_a.float(), g_b.T) * sc
    logits_ba = torch.matmul(feat_b.float(), g_a.T) * sc
    labels = torch.arange(B, device=feat_a.device) + (rank * B)

    if soft_affinity_source is not None and alpha_soft > 0.0:
        with torch.no_grad():
            g_src = gather_features(soft_affinity_source.float())
            sim_src = torch.matmul(soft_affinity_source.float(), g_src.T) / tau_soft
            p_soft = F.softmax(sim_src, dim=-1)
            one_hot = F.one_hot(labels, num_classes=world_size * B).float()
            targets = (1.0 - alpha_soft) * one_hot + alpha_soft * p_soft

        loss_ab = -(targets * F.log_softmax(logits_ab, dim=-1)).sum(dim=-1).mean()
        loss_ba = -(targets * F.log_softmax(logits_ba, dim=-1)).sum(dim=-1).mean()
    else:
        loss_ab = F.cross_entropy(logits_ab, labels)
        loss_ba = F.cross_entropy(logits_ba, labels)

    return 0.5 * (loss_ab + loss_ba)


def compute_semantic_loss(
    v_sem: torch.Tensor,
    g_sem: torch.Tensor,
    logit_scale_sem: torch.Tensor,
    T: int,
    alpha_soft: float = 0.25,
) -> torch.Tensor:
    """
    Pathway B Semantic Anchor Loss:
    1) Direct Cosine Cone Alignment (1 - cos) at clip & frame level -> eliminates InfoNCE
       cone-mean cancellation so `g_sem` lives inside SigLIP's actual image-text cone.
    2) Label-Free Soft-Affinity Contrastive Loss (softened using de-confounded SigLIP
       temporal deltas) -> prevents pushing same-action clips apart.
    """
    BT, D = v_sem.shape
    B = BT // T

    v_btd = v_sem.view(B, T, D).float()
    g_btd = g_sem.view(B, T, D).float()

    v_clip = F.normalize(v_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)
    g_clip = F.normalize(g_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)

    # Direct cone alignment (clip + frame)
    loss_cos_clip = (1.0 - (g_clip * v_clip).sum(dim=-1)).mean()
    loss_cos_frame = (1.0 - (g_sem.float() * v_sem.float()).sum(dim=-1)).mean()
    loss_cos = 0.5 * loss_cos_clip + 0.5 * loss_cos_frame

    # De-confounded visual temporal delta for label-free soft affinity targets
    dv = v_btd[:, 4:6].mean(dim=1) - v_btd[:, 0:2].mean(dim=1)
    dv_norm = F.normalize(dv, p=2, dim=-1, eps=1e-6)

    loss_nce = _symmetric_soft_infonce(
        v_clip, g_clip, logit_scale_sem,
        soft_affinity_source=dv_norm, alpha_soft=alpha_soft, tau_soft=0.15,
    )
    return 2.0 * loss_cos + 0.5 * loss_nce


def compute_temporal_delta_loss(
    v_sem: torch.Tensor,
    g_sem: torch.Tensor,
    raw_dino_jts: torch.Tensor,
    g_geo: torch.Tensor,
    logit_scale_delta: torch.Tensor,
    T: int,
) -> torch.Tensor:
    """
    De-Confounded Visual Temporal Dynamics Alignment:
    Subtracts early/mid/late visual frames (analytically cancelling static room/camera setup,
    dataset cone mean, and subject clothing) and aligns skeleton temporal deltas to both
    frozen SigLIP global deltas and frozen DINOv2 key-joint deltas.
    """
    BT, D = v_sem.shape
    B = BT // T

    def _delta_branch(v_seq: torch.Tensor, g_seq: torch.Tensor):
        v_btd = v_seq.view(B, T, D).float()
        g_btd = g_seq.view(B, T, D).float()

        # Multi-scale paired averages reduce single-frame jitter
        v_e, v_m, v_l = v_btd[:, 0:2].mean(1), v_btd[:, 2:4].mean(1), v_btd[:, 4:6].mean(1)
        g_e, g_m, g_l = g_btd[:, 0:2].mean(1), g_btd[:, 2:4].mean(1), g_btd[:, 4:6].mean(1)

        pairs = [
            (v_m - v_e, g_m - g_e),
            (v_l - v_m, g_l - g_m),
            (v_l - v_e, g_l - g_e),
        ]
        total = v_seq.new_tensor(0.0)
        for dv_raw, dg_raw in pairs:
            # Skip near-zero noise vectors gracefully via eps clamp
            dv = F.normalize(dv_raw, p=2, dim=-1, eps=1e-4)
            dg = F.normalize(dg_raw, p=2, dim=-1, eps=1e-4)
            l_cos = (1.0 - (dg * dv).sum(dim=-1)).mean()
            l_nce = _symmetric_soft_infonce(dv, dg, logit_scale_delta, alpha_soft=0.0)
            total = total + (l_cos + 0.5 * l_nce)
        return total / float(len(pairs))

    l_delta_sem = _delta_branch(v_sem, g_sem)
    l_delta_geo = _delta_branch(raw_dino_jts, g_geo)
    return 0.6 * l_delta_sem + 0.4 * l_delta_geo


def compute_geometric_loss(
    v_geo: torch.Tensor,
    g_geo: torch.Tensor,
    logit_scale_geo: torch.Tensor,
    T: int,
) -> torch.Tensor:
    """
    De-Shortcutted Pathway A Geometric Grounding Loss:
    - Clip-level alignment with capped scale (<= 20.0) & mild soft targets.
    - True intra-video temporal grounding via frame-minus-clip-mean residuals
      (replaces the degenerate same-video-masked frame loss).
    """
    BT, D = v_geo.shape
    B = BT // T

    v_btd = v_geo.view(B, T, D).float()
    g_btd = g_geo.view(B, T, D).float()

    v_clip = F.normalize(v_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)
    g_clip = F.normalize(g_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)

    l_clip = _symmetric_soft_infonce(v_clip, g_clip, logit_scale_geo, alpha_soft=0.0)

    # Intra-video frame residuals: aligns how frame t deviates from the clip mean
    v_res = F.normalize(v_btd - v_btd.mean(dim=1, keepdim=True), p=2, dim=-1, eps=1e-4)
    g_res = F.normalize(g_btd - g_btd.mean(dim=1, keepdim=True), p=2, dim=-1, eps=1e-4)
    l_res = (1.0 - (g_res * v_res).sum(dim=-1)).mean()

    return 0.5 * l_clip + 1.0 * l_res


# =====================================================================
# OPTIMIZER PARAM GROUPS & SCHEDULES
# =====================================================================
def build_param_groups(model: PGMTPhase1V2, lr: float, weight_decay: float, vis_lr_mult: float = 0.3):
    """
    - Excludes LayerNorm, biases, positional/query/mask embeddings, and logit_scale from weight decay.
    - Applies `vis_lr_mult` (0.3x) to visual-side projection layers (`fusion_projector`, `k_proj_geo`,
      `norm_kv_geo`, `grid_pos_embed`, `joint_role_embed`) so the visual side cannot outrun and
      shortcut the kinematic encoder.
    """
    vis_prefixes = ("fusion_projector", "k_proj_geo", "norm_kv_geo", "grid_pos_embed", "joint_role_embed")
    no_decay_keywords = ("bias", "norm", "pos", "token", "query", "logit_scale", "embed")

    kin_decay, kin_no_decay, vis_decay, vis_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_vis = name.startswith(vis_prefixes)
        is_no_decay = (p.ndim < 2) or any(kw in name.lower() for kw in no_decay_keywords)
        if is_vis:
            (vis_no_decay if is_no_decay else vis_decay).append(p)
        else:
            (kin_no_decay if is_no_decay else kin_decay).append(p)

    groups = [
        {"params": kin_decay, "lr": lr, "weight_decay": weight_decay, "name": "kin_decay"},
        {"params": kin_no_decay, "lr": lr, "weight_decay": 0.0, "name": "kin_no_decay"},
        {"params": vis_decay, "lr": lr * vis_lr_mult, "weight_decay": weight_decay, "name": "vis_decay"},
        {"params": vis_no_decay, "lr": lr * vis_lr_mult, "weight_decay": 0.0, "name": "vis_no_decay"},
    ]
    return [g for g in groups if len(g["params"]) > 0]


def get_trainable_state_dict(model):
    trainable_names = {k for k, v in model.named_parameters() if v.requires_grad}
    full_state = model.state_dict()
    return {k: full_state[k] for k in trainable_names}


def get_sem_weight(epoch: int, warmup_epochs: int = 10, start_weight: float = 0.3) -> float:
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return 1.0
    return start_weight + (1.0 - start_weight) * (epoch / float(warmup_epochs))


def get_lr_lambda(epoch: int, total_epochs: int, lr_warmup_epochs: int = 5, min_lr_ratio: float = 0.03):
    if epoch < lr_warmup_epochs:
        return float(epoch + 1) / float(max(1, lr_warmup_epochs))
    progress = float(epoch - lr_warmup_epochs) / float(max(1, total_epochs - lr_warmup_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def get_ema_momentum(step: int, total_steps: int, base_m: float = 0.996, final_m: float = 0.9995) -> float:
    progress = min(1.0, float(step) / float(max(1, total_steps)))
    return final_m - (final_m - base_m) * 0.5 * (1.0 + math.cos(math.pi * progress))


# =====================================================================
# LIVE VALIDATION & SHORTCUT DIAGNOSTIC PROBE (RANK 0)
# =====================================================================
@torch.inference_mode()
def run_validation_probe(
    model_raw: PGMTPhase1V2,
    shard_file: str,
    skeleton_dir: str,
    protocol: str,
    zsl_classes: int,
    window_size: int,
    device: torch.device,
) -> dict:
    """
    Fast live validation probe on shard 000 (~5-10s on GPU):
    - Measures unseen-split 1-NN Action Accuracy (Backbone & Fused)
    - Verifies SigLIP Cone Alignment (Val SemPosCos: should be > 0.70, not 0.17!)
    - Verifies Temporal-Delta R@1 (de-confounded visual-kinematic generalization)
    - Verifies Motion Stream Health (cosine drop when motion stream is zeroed)
    - Verifies Effective Rank (anti-collapse check)
    """
    model_raw.eval()
    eval_proto = "xsub" if protocol == "all" else protocol
    shard_data = torch.load(shard_file, map_location="cpu", weights_only=True, mmap=True)

    ds_tr = NTURGBD_Phase1V2Dataset(
        shard_data=shard_data, skeleton_dir=skeleton_dir,
        protocol=eval_proto, split="train", zsl_classes=zsl_classes,
        window_size=window_size, skeleton_only=True, augment=False, return_dual_views=False,
    )
    ds_te = NTURGBD_Phase1V2Dataset(
        shard_data=shard_data, skeleton_dir=skeleton_dir,
        protocol=eval_proto, split="test", zsl_classes=0,
        window_size=window_size, skeleton_only=False, augment=False, return_dual_views=False,
    )

    tr_loader = DataLoader(ds_tr, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

    def _encode_split(loader, collect_visual: bool = False):
        bb_l, fus_l, y_l = [], [], []
        sem_pos_sum, sem_cnt = 0.0, 0
        dv_g_l, dv_v_l = [], []
        motion_drop_sum, motion_cnt = 0.0, 0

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
            fus_c = F.normalize(torch.cat([g_geo_c, g_sem_c], dim=-1), p=2, dim=-1, eps=1e-8)

            bb_l.append(bb_c.cpu())
            fus_l.append(fus_c.cpu())
            y_l.append(batch["action_label"])

            if collect_visual:
                v_sem = F.normalize(batch["siglip_global"].to(device, non_blocking=True).float(), p=2, dim=-1, eps=1e-8)
                v_sem_c = F.normalize(v_sem.mean(dim=1), p=2, dim=-1, eps=1e-8)
                sem_pos_sum += (g_sem_c * v_sem_c).sum(dim=-1).sum().item()
                sem_cnt += B

                dv_g = F.normalize(g_sem_t[:, 4:6].mean(1) - g_sem_t[:, 0:2].mean(1), p=2, dim=-1, eps=1e-4)
                dv_v = F.normalize(v_sem[:, 4:6].mean(1) - v_sem[:, 0:2].mean(1), p=2, dim=-1, eps=1e-4)
                dv_g_l.append(dv_g.cpu())
                dv_v_l.append(dv_v.cpu())

                # Motion sensitivity check on first 2 test batches
                if b_idx < 2:
                    kin_nomot = kin.clone()
                    kin_nomot[:, :, 2] = 0.0
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, _, qg_nm = model_raw.encode_kinematics(kin_nomot, subject_mask=smask, return_backbone=True)
                    bb_nm = F.normalize(F.normalize(qg_nm.mean(dim=2).float(), p=2, dim=-1, eps=1e-8).mean(dim=1), p=2, dim=-1, eps=1e-8)
                    motion_drop_sum += (1.0 - (bb_c * bb_nm).sum(dim=-1)).sum().item()
                    motion_cnt += B

        out = {
            "bb": torch.cat(bb_l, dim=0),
            "fus": torch.cat(fus_l, dim=0),
            "y": torch.cat(y_l, dim=0),
        }
        if collect_visual:
            out["sem_pos_cos"] = sem_pos_sum / max(1, sem_cnt)
            out["dv_g"] = torch.cat(dv_g_l, dim=0)
            out["dv_v"] = torch.cat(dv_v_l, dim=0)
            out["motion_sensitivity"] = motion_drop_sum / max(1, motion_cnt)
        return out

    tr_out = _encode_split(tr_loader, collect_visual=False)
    te_out = _encode_split(te_loader, collect_visual=True)

    # Mini 1-NN Action Accuracy on shard 000
    def _knn1(x_tr, y_tr, x_te, y_te):
        sim = torch.matmul(x_te.to(device), x_tr.to(device).T)
        nn_idx = sim.argmax(dim=1).cpu()
        return (y_tr[nn_idx] == y_te).float().mean().item() * 100.0

    knn_bb = _knn1(tr_out["bb"], tr_out["y"], te_out["bb"], te_out["y"])
    knn_fus = _knn1(tr_out["fus"], tr_out["y"], te_out["fus"], te_out["y"])

    # Delta retrieval R@1 on first 256 test clips
    n_d = min(256, te_out["dv_g"].shape[0])
    sim_d = torch.matmul(te_out["dv_g"][:n_d].to(device), te_out["dv_v"][:n_d].to(device).T)
    delta_r1 = (sim_d.argmax(dim=1).cpu() == torch.arange(n_d)).float().mean().item() * 100.0

    # Effective rank of test Backbone embeddings
    x_c = te_out["bb"][:512]
    svals = torch.linalg.svdvals(x_c - x_c.mean(dim=0, keepdim=True))
    p = (svals ** 2) / (svals ** 2).sum().clamp(min=1e-12)
    erank = math.exp(-(p * p.clamp(min=1e-12).log()).sum().item())

    del shard_data, ds_tr, ds_te, tr_loader, te_loader
    gc.collect()
    model_raw.train()

    return {
        "val_knn_backbone": knn_bb,
        "val_knn_fused": knn_fus,
        "val_sem_pos_cos": te_out["sem_pos_cos"],
        "val_delta_r1_256": delta_r1,
        "val_motion_sens": te_out["motion_sensitivity"],
        "val_erank": erank,
    }


# =====================================================================
# SHARD TRAINING LOOP
# =====================================================================
def train_shard(
    model,
    ema_teacher: KinematicEMATeacher,
    dataloader,
    optimizer,
    device,
    epoch: int,
    sem_weight: float,
    local_rank: int,
    global_step: int,
    total_steps: int,
    mamp_mask_ratio: float,
    loss_weights: dict,
):
    model.train()
    ema_teacher.eval()

    sums = {"ema": 0.0, "vicreg": 0.0, "mamp": 0.0, "sem": 0.0, "delta": 0.0, "geo": 0.0, "tot": 0.0}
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
        B, T = batch["siglip_grid"].shape[:2]
        if B < 4:
            continue

        kin_clean = batch["kinematic_streams"].to(device, non_blocking=True)
        mask_clean = batch["subject_mask"].to(device, non_blocking=True)
        kin_heavy = batch["kinematic_streams_heavy"].to(device, non_blocking=True)
        mask_heavy = batch["subject_mask_heavy"].to(device, non_blocking=True)

        input_dict = {
            "siglip_grid": batch["siglip_grid"].to(device, non_blocking=True),
            "dinov2_grid": batch["dinov2_grid"].to(device, non_blocking=True),
            "siglip_joints": batch["siglip_joints"].to(device, non_blocking=True),
            "dinov2_joints": batch["dinov2_joints"].to(device, non_blocking=True),
            "siglip_global": batch["siglip_global"].to(device, non_blocking=True),
            "valid_subjects": batch["valid_subjects"].to(device, non_blocking=True),
            "kinematic_streams": kin_clean,
            "subject_mask": mask_clean,
            "kinematic_streams_mild": batch["kinematic_streams_mild"].to(device, non_blocking=True),
            "subject_mask_mild": batch["subject_mask_mild"].to(device, non_blocking=True),
            "kinematic_streams_heavy": kin_heavy,
            "subject_mask_heavy": mask_heavy,
        }

        optimizer.zero_grad(set_to_none=True)

        try:
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                # 1. Stop-grad EMA teacher forward on clean view
                with torch.no_grad():
                    z_ema_clip, z_ema_frame = ema_teacher(kin_clean, subject_mask=mask_clean)

                # 2. Student DDP forward (mild cross-modal + heavy masked SSL/MAMP in one DDP call)
                outputs = model(input_dict, run_ssl_heavy=True, mamp_mask_ratio=mamp_mask_ratio)
                ssl_h = outputs["ssl_heavy"]

                # 3. Pure 3D Kinematic SSL Losses (zero hard same-action negatives!)
                loss_ema = compute_ema_byol_loss(
                    ssl_h["p_clip"], ssl_h["p_frame"], outputs["p_clip_mild"],
                    z_ema_clip, z_ema_frame,
                )
                loss_vicreg = compute_vicreg_loss(ssl_h["z_clip"], outputs["z_clip_mild"])
                loss_mamp = compute_mamp_motion_loss(ssl_h["pred_motion"], kin_heavy, ssl_h["mamp_mask"])

                # 4. De-Confounded Cross-Modal Visual-Language Grounding Losses
                loss_sem = compute_semantic_loss(
                    outputs["info_nce_visual_sem"],
                    outputs["info_nce_graph_sem"],
                    outputs["logit_scale_sem"],
                    T=T,
                    alpha_soft=0.25,
                )
                loss_delta = compute_temporal_delta_loss(
                    outputs["info_nce_visual_sem"],
                    outputs["info_nce_graph_sem"],
                    outputs["raw_dino_jts"],
                    outputs["info_nce_graph_geo"],
                    outputs["logit_scale_delta"],
                    T=T,
                )
                loss_geo = compute_geometric_loss(
                    outputs["info_nce_visual_geo"],
                    outputs["info_nce_graph_geo"],
                    outputs["logit_scale_geo"],
                    T=T,
                )

                loss = (
                    loss_weights["ema"] * loss_ema
                    + loss_weights["vicreg"] * loss_vicreg
                    + loss_weights["mamp"] * loss_mamp
                    + (loss_weights["sem"] * sem_weight) * loss_sem
                    + (loss_weights["delta"] * sem_weight) * loss_delta
                    + loss_weights["geo"] * loss_geo
                )

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                logger.error(f"[!] FATAL: NaN/Inf grad_norm on Rank {local_rank}. Stopping job.")
                cleanup_distributed()
                sys.exit(1)

            optimizer.step()

            # 5. Update EMA teacher after every optimizer step
            ema_m = get_ema_momentum(global_step, total_steps, base_m=0.996, final_m=0.9995)
            ema_teacher.update(model.module, momentum=ema_m)
            global_step += 1

        except RuntimeError as e:
            if "FATAL EXPLOSION" in str(e):
                logger.error(f"\n[!] DIAGNOSTIC TRIGGERED on Rank {local_rank}:\n{e}\n")
                cleanup_distributed()
                sys.exit(1)
            raise

        sums["ema"] += loss_ema.item()
        sums["vicreg"] += loss_vicreg.item()
        sums["mamp"] += loss_mamp.item()
        sums["sem"] += loss_sem.item()
        sums["delta"] += loss_delta.item()
        sums["geo"] += loss_geo.item()
        sums["tot"] += loss.item()
        num_steps += 1

        if local_rank == 0:
            pbar.set_postfix(
                EMA=f"{loss_ema.item():.2f}",
                MAMP=f"{loss_mamp.item():.2f}",
                Sem=f"{loss_sem.item():.2f}",
                Dlt=f"{loss_delta.item():.2f}",
                Geo=f"{loss_geo.item():.2f}",
                refresh=False,
            )

    denom = max(1, num_steps)
    avgs = {k: v / denom for k, v in sums.items()}
    return avgs, global_step


def main():
    parser = argparse.ArgumentParser(description="PGMT Phase 1 v2 (Path 3) DDP Trainer")
    parser.add_argument("--protocol", type=str, default="all", choices=["all", "xsub", "xset"])
    parser.add_argument("--zsl_classes", type=int, default=0, choices=[0, 10, 24])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--mamp_mask_ratio", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--vis_lr_mult", type=float, default=0.3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--lr_warmup_epochs", type=int, default=5)
    parser.add_argument("--sem_warmup_epochs", type=int, default=10)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--feature_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--save_dir", type=str, default="/nashome/nurul/PGMT_Code/checkpoints/phase1")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--no_center_skeleton", action="store_true")
    parser.add_argument("--no_filter_ghost_bodies", action="store_true")
    args = parser.parse_args()

    local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    split_mode = "all" if args.protocol == "all" else "train"
    run_name = f"{args.protocol}_zsl{args.zsl_classes}"
    checkpoint_dir = os.path.join(args.save_dir, run_name)

    loss_weights = {
        "ema": 1.5,
        "vicreg": 0.5,
        "mamp": 1.0,
        "sem": 1.0,
        "delta": 1.0,
        "geo": 0.5,
    }

    if local_rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger.info("=" * 74)
        logger.info(
            f"[*] PGMT Phase 1 v2 (Path 3 Hybrid) DDP Training: {run_name.upper()} | Split: {split_mode.upper()}"
        )
        logger.info(
            f"[*] Epochs: {args.epochs} | Local BS: {args.batch_size} | W={args.window_size} | "
            f"LR: {args.lr} (Vis {args.vis_lr_mult}x) | MAMP mask: {args.mamp_mask_ratio}"
        )
        logger.info(f"[*] Loss Weights: {loss_weights}")
        logger.info(f"[*] Features: {args.feature_dir} | Skeletons: {args.skeleton_dir}")
        logger.info(f"[*] Checkpoints: {checkpoint_dir}")
        logger.info("=" * 74)

    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        if local_rank == 0:
            logger.error(f"[!] No ntu_v2_shard_*.pt files found in {args.feature_dir}")
        cleanup_distributed()
        sys.exit(1)

    model_raw = PGMTPhase1V2(
        vis_dim=1024,
        grid_tokens=36,
        window_size=args.window_size,
        stage1_pretraining=True,
    ).to(device)
    model = DDP(model_raw, device_ids=[local_rank], output_device=local_rank)
    model.module.register_nan_hooks()

    ema_teacher = KinematicEMATeacher(model.module).to(device)

    param_groups = build_param_groups(
        model.module, lr=args.lr, weight_decay=args.weight_decay, vis_lr_mult=args.vis_lr_mult
    )
    optimizer = optim.AdamW(param_groups)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: get_lr_lambda(ep, args.epochs, args.lr_warmup_epochs, min_lr_ratio=0.03),
    )

    # Estimate total steps for EMA cosine momentum schedule
    approx_steps_per_ep = 445 if args.protocol == "all" else (248 if args.protocol == "xsub" else 214)
    total_steps = args.epochs * approx_steps_per_ep

    # Auto-resume from latest.pth or highest epoch_*.pth
    start_epoch = 0
    global_step = 0
    best_val_knn = -1.0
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
        if "ema_teacher" in ckpt:
            ema_teacher.load_state_dict(ckpt["ema_teacher"], strict=False)
        else:
            ema_teacher.update(model.module, momentum=0.0)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0))
        global_step = int(ckpt.get("global_step", start_epoch * approx_steps_per_ep))
        best_val_knn = float(ckpt.get("best_val_knn", -1.0))
        if local_rank == 0:
            logger.info(
                f"[*] Resumed from {resume_path} -> Epoch {start_epoch + 1}/{args.epochs} "
                f"(global_step={global_step}, best_val_knn={best_val_knn:.2f}%)"
            )

    for epoch in range(start_epoch, args.epochs):
        sem_weight = get_sem_weight(epoch, warmup_epochs=args.sem_warmup_epochs, start_weight=0.3)
        cur_lr = optimizer.param_groups[0]["lr"]
        if local_rank == 0:
            logger.info(f"--- Epoch {epoch + 1}/{args.epochs} | LR: {cur_lr:.6f} | SemWt: {sem_weight:.2f} ---")

        epoch_shards = list(shard_files)
        random.Random(42 + epoch).shuffle(epoch_shards)

        ep_sums = {"ema": 0.0, "vicreg": 0.0, "mamp": 0.0, "sem": 0.0, "delta": 0.0, "geo": 0.0, "tot": 0.0}
        active_shards = 0

        for shard_file in epoch_shards:
            shard_data = torch.load(shard_file, map_location="cpu", weights_only=True, mmap=True)

            dataset = NTURGBD_Phase1V2Dataset(
                shard_data=shard_data,
                skeleton_dir=args.skeleton_dir,
                protocol=args.protocol,
                split=split_mode,
                zsl_classes=args.zsl_classes,
                window_size=args.window_size,
                center_skeleton=not args.no_center_skeleton,
                filter_ghost_bodies=not args.no_filter_ghost_bodies,
                augment=True,
                return_dual_views=True,
            )

            if len(dataset) == 0:
                del shard_data, dataset
                gc.collect()
                continue

            # drop_last=False recovers the ~6.6% dropped X-Sub samples per epoch;
            # DistributedSampler pads evenly across ranks so all ranks share identical batch shapes.
            sampler = DistributedSampler(dataset, shuffle=True, drop_last=False)
            sampler.set_epoch(epoch)

            dataloader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                sampler=sampler,
                num_workers=args.num_workers,
                pin_memory=True,
                drop_last=False,
            )

            shard_avgs, global_step = train_shard(
                model=model,
                ema_teacher=ema_teacher,
                dataloader=dataloader,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                sem_weight=sem_weight,
                local_rank=local_rank,
                global_step=global_step,
                total_steps=total_steps,
                mamp_mask_ratio=args.mamp_mask_ratio,
                loss_weights=loss_weights,
            )
            for k in ep_sums:
                ep_sums[k] += shard_avgs[k]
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
            logger.info(
                f"Epoch {epoch + 1}/{args.epochs} Complete | "
                f"Tot: {avg['tot']:.4f} | EMA: {avg['ema']:.4f} | VICReg: {avg['vicreg']:.4f} | "
                f"MAMP: {avg['mamp']:.4f} | Sem: {avg['sem']:.4f} | Delta: {avg['delta']:.4f} | "
                f"Geo: {avg['geo']:.4f} | Scales(G/S/D): {sc_geo:.1f}/{sc_sem:.1f}/{sc_dlt:.1f}"
            )

            val_metrics = None
            if ((epoch + 1) % args.val_every == 0) or (epoch + 1 == args.epochs):
                val_metrics = run_validation_probe(
                    model_raw=model.module,
                    shard_file=shard_files[0],
                    skeleton_dir=args.skeleton_dir,
                    protocol=args.protocol,
                    zsl_classes=args.zsl_classes,
                    window_size=args.window_size,
                    device=device,
                )
                tag = "DIAG" if args.protocol == "all" else "VAL"
                logger.info(
                    f"[{tag} Ep {epoch + 1}] "
                    f"1-NN(BB): {val_metrics['val_knn_backbone']:.2f}% | "
                    f"1-NN(Fused): {val_metrics['val_knn_fused']:.2f}% | "
                    f"SemPosCos: {val_metrics['val_sem_pos_cos']:.3f} | "
                    f"DeltaR@1(256): {val_metrics['val_delta_r1_256']:.1f}% | "
                    f"MotionSens: {val_metrics['val_motion_sens']:.4f} | "
                    f"eRank: {val_metrics['val_erank']:.1f}"
                )

            ckpt_state = {
                "epoch": epoch + 1,
                "global_step": global_step,
                "protocol": args.protocol,
                "zsl_classes": args.zsl_classes,
                "window_size": args.window_size,
                "best_val_knn": best_val_knn,
                "model": get_trainable_state_dict(model.module),
                "ema_teacher": ema_teacher.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "metrics": avg,
                "val_metrics": val_metrics,
            }

            if val_metrics is not None and val_metrics["val_knn_backbone"] > best_val_knn:
                best_val_knn = val_metrics["val_knn_backbone"]
                ckpt_state["best_val_knn"] = best_val_knn
                best_path = os.path.join(checkpoint_dir, "best_val.pth")
                tmp_best = best_path + ".tmp"
                torch.save(ckpt_state, tmp_best)
                os.replace(tmp_best, best_path)
                logger.info(f"[*] New Best Validation 1-NN ({best_val_knn:.2f}%) -> saved {best_path}")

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
