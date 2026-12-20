import os
import sys
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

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

from phase1.dataset import NTURGBD_Phase1V3Dataset
from phase1.architecture import PGMTPhase1V3, KinematicEMATeacherV3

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
# V3 UNIFIED LABEL-FREE LOSS FUNCTIONS (10 GRANULAR TELEMETRY TERMS)
# =====================================================================
def compute_ema_backbone_loss(ssl_h: dict, p_clip_mild: torch.Tensor, ema_out: dict) -> torch.Tensor:
    l_hc = (2.0 - 2.0 * (ssl_h["p_clip"] * ema_out["z_clip"].detach()).sum(dim=-1)).mean()
    l_hf = (2.0 - 2.0 * (ssl_h["p_frame"] * ema_out["z_frame"].detach()).sum(dim=-1)).mean()
    l_hs = (2.0 - 2.0 * (ssl_h["p_seg3"] * ema_out["z_seg3"].detach()).sum(dim=-1)).mean()
    l_hd = (2.0 - 2.0 * (ssl_h["p_delta"] * ema_out["z_delta"].detach()).sum(dim=-1)).mean()
    l_mc = (2.0 - 2.0 * (p_clip_mild * ema_out["z_clip"].detach()).sum(dim=-1)).mean()
    return 0.35 * l_hc + 0.20 * l_hf + 0.20 * l_hs + 0.10 * l_hd + 0.15 * l_mc


def compute_ema_heads_losses(ssl_h: dict, ema_out: dict):
    """Returns separate (l_ema_geo, l_ema_sem) for granular telemetry."""
    l_geo = (1.0 - (ssl_h["g_geo_clip"] * ema_out["g_geo_clip"].detach()).sum(dim=-1)).mean()
    l_sem = (1.0 - (ssl_h["g_sem_clip"] * ema_out["g_sem_clip"].detach()).sum(dim=-1)).mean()
    return l_geo, l_sem


def compute_vicreg_loss(
    z_heavy: torch.Tensor,
    z_mild: torch.Tensor,
    bb_clip: torch.Tensor = None,
) -> torch.Tensor:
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

    proj_vc = 0.5 * (_var_cov(z_heavy) + _var_cov(z_mild))
    if bb_clip is not None:
        # Directly regularize raw backbone q_graph clip representation BEFORE ssl_projector's
        # LayerNorm so backbone eRank cannot collapse even if ssl_projector re-expands variance!
        return 0.5 * proj_vc + 0.5 * _var_cov(bb_clip)
    return proj_vc


def compute_mamp_v3_loss(
    pred_motion: torch.Tensor,
    kin_heavy: torch.Tensor,
    mask_heavy: torch.Tensor,
    mamp_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Asymmetric 80.8% Motion-Guided MAMP Loss over 9 multi-stride kinematic channels:
      [stride-1 joint vel (3), stride-2 joint vel (3), stride-1 bone vel (3)].
    """
    j_pos = kin_heavy[:, :, 0].float()
    j_vel1 = kin_heavy[:, :, 2].float()
    b_vel1 = kin_heavy[:, :, 3].float()

    j_vel2 = j_vel1.clone()
    if j_pos.shape[2] > 2:
        raw_v2 = j_pos[:, :, 2:] - j_pos[:, :, :-2]
        valid_v2 = (mask_heavy[:, :, 2:] & mask_heavy[:, :, :-2]).unsqueeze(-1).unsqueeze(-1).float()
        j_vel2[:, :, 2:] = raw_v2 * valid_v2

    def _rms_norm(t: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(t.pow(2).mean(dim=(1, 2, 3, 4, 5), keepdim=True) + 1e-6).clamp(min=0.01)
        return (t / rms).clamp(-10.0, 10.0)

    target_9 = torch.cat([_rms_norm(j_vel1), _rms_norm(j_vel2), _rms_norm(b_vel1)], dim=-1)
    diff = F.smooth_l1_loss(pred_motion.float(), target_9, reduction="none", beta=0.5).mean(dim=-1)
    mask_f = mamp_mask.float()
    return (diff * mask_f).sum() / mask_f.sum().clamp(min=1.0)


def compute_query_orth_loss(q_graph: torch.Tensor) -> torch.Tensor:
    B, T, Q, D = q_graph.shape
    qn = F.normalize(q_graph.float().reshape(B * T, Q, D), p=2, dim=-1, eps=1e-8)
    gram = torch.bmm(qn, qn.transpose(1, 2))
    eye = torch.eye(Q, device=gram.device, dtype=gram.dtype).unsqueeze(0)
    off = gram * (1.0 - eye)
    return off.pow(2).sum(dim=(1, 2)).mean() / float(Q * (Q - 1))


def _symmetric_soft_infonce(
    feat_a: torch.Tensor,
    feat_b: torch.Tensor,
    scale: torch.Tensor,
    soft_affinity_source: torch.Tensor = None,
    alpha_soft: float = 0.0,
    tau_soft: float = 0.15,
) -> torch.Tensor:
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


def compute_semantic_v3_loss(
    v_sem: torch.Tensor,
    g_sem: torch.Tensor,
    logit_scale_sem: torch.Tensor,
    T: int,
    alpha_soft: float = 0.35,
) -> torch.Tensor:
    """
    Pure Global SigLIP Cone Alignment (siglip_joints verified 0.80% random vs SiglipTextModel,
    so Sem aligns strictly to MAP-pooled siglip_global to protect Zero-Shot text alignment!).
    """
    BT, D = v_sem.shape
    B = BT // T
    v_btd = v_sem.view(B, T, D).float()
    g_btd = g_sem.view(B, T, D).float()

    v_clip = F.normalize(v_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)
    g_clip = F.normalize(g_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)

    loss_cos_clip = (1.0 - (g_clip * v_clip).sum(dim=-1)).mean()
    loss_cos_frame = (1.0 - (g_sem.float() * v_sem.float()).sum(dim=-1)).mean()
    loss_cos = 0.5 * loss_cos_clip + 0.5 * loss_cos_frame

    with torch.no_grad():
        g_vclip = gather_features(v_clip)
        v_centered = F.normalize(v_clip - g_vclip.mean(dim=0, keepdim=True), p=2, dim=-1, eps=1e-6)
        dv = F.normalize(v_btd[:, 4:6].mean(dim=1) - v_btd[:, 0:2].mean(dim=1), p=2, dim=-1, eps=1e-6)
        aff_src = F.normalize(0.5 * v_centered + 0.5 * dv, p=2, dim=-1, eps=1e-6)

    loss_nce = _symmetric_soft_infonce(
        v_clip, g_clip, logit_scale_sem,
        soft_affinity_source=aff_src, alpha_soft=alpha_soft, tau_soft=0.18,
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
    BT, D = v_sem.shape
    B = BT // T

    def _delta_branch(v_seq: torch.Tensor, g_seq: torch.Tensor):
        v_btd = v_seq.view(B, T, D).float()
        g_btd = g_seq.view(B, T, D).float()
        v_e, v_m, v_l = v_btd[:, 0:2].mean(1), v_btd[:, 2:4].mean(1), v_btd[:, 4:6].mean(1)
        g_e, g_m, g_l = g_btd[:, 0:2].mean(1), g_btd[:, 2:4].mean(1), g_btd[:, 4:6].mean(1)
        pairs = [(v_m - v_e, g_m - g_e), (v_l - v_m, g_l - g_m), (v_l - v_e, g_l - g_e)]
        total = v_seq.new_tensor(0.0)
        for dv_raw, dg_raw in pairs:
            dv = F.normalize(dv_raw, p=2, dim=-1, eps=1e-4)
            dg = F.normalize(dg_raw, p=2, dim=-1, eps=1e-4)
            l_cos = (1.0 - (dg * dv).sum(dim=-1)).mean()
            l_nce = _symmetric_soft_infonce(dv, dg, logit_scale_delta, alpha_soft=0.0)
            total = total + (l_cos + 0.5 * l_nce)
        return total / float(len(pairs))

    return 0.6 * _delta_branch(v_sem, g_sem) + 0.4 * _delta_branch(raw_dino_jts, g_geo)


def compute_geometric_v3_losses(
    v_geo: torch.Tensor,
    g_geo: torch.Tensor,
    v_geo_parts: torch.Tensor,
    g_geo_parts: torch.Tensor,
    has_valid_subj: torch.Tensor,
    logit_scale_geo: torch.Tensor,
    logit_scale_part: torch.Tensor,
    T: int,
):
    """Returns separate (l_geo_global, l_geo_part) for granular telemetry."""
    BT, D = v_geo.shape
    B = BT // T

    v_btd = v_geo.view(B, T, D).float()
    g_btd = g_geo.view(B, T, D).float()
    v_clip = F.normalize(v_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)
    g_clip = F.normalize(g_btd.mean(dim=1), p=2, dim=-1, eps=1e-8)

    l_clip = _symmetric_soft_infonce(v_clip, g_clip, logit_scale_geo, alpha_soft=0.0)
    v_res = F.normalize(v_btd - v_btd.mean(dim=1, keepdim=True), p=2, dim=-1, eps=1e-4)
    g_res = F.normalize(g_btd - g_btd.mean(dim=1, keepdim=True), p=2, dim=-1, eps=1e-4)
    l_res = (1.0 - (g_res * v_res).sum(dim=-1)).mean()
    l_geo_global = 0.5 * l_clip + 1.0 * l_res

    vp_btd = v_geo_parts.view(B, T, 4, D).float()
    gp_btd = g_geo_parts.view(B, T, 4, D).float()
    part_nce_sum = v_geo.new_tensor(0.0)
    for q in range(4):
        vp_c = F.normalize(vp_btd[:, :, q].mean(dim=1), p=2, dim=-1, eps=1e-8)
        gp_c = F.normalize(gp_btd[:, :, q].mean(dim=1), p=2, dim=-1, eps=1e-8)
        part_nce_sum = part_nce_sum + _symmetric_soft_infonce(vp_c, gp_c, logit_scale_part, alpha_soft=0.0)
    l_part_nce = part_nce_sum / 4.0

    part_cos = (1.0 - (g_geo_parts.float() * v_geo_parts.float()).sum(dim=-1)).mean(dim=-1)
    valid_f = has_valid_subj.float()
    l_part_cos = (part_cos * valid_f).sum() / valid_f.sum().clamp(min=1.0)
    l_geo_part = 0.5 * l_part_nce + l_part_cos

    return l_geo_global, l_geo_part


# =====================================================================
# OPTIMIZER PARAM GROUPS, SCHEDULES & TELEMETRY HELPERS
# =====================================================================
def build_param_groups(model: PGMTPhase1V3, lr: float, weight_decay: float, vis_lr_mult: float = 0.25):
    vis_prefixes = ("fusion_projector", "k_proj_geo", "norm_kv_geo", "grid_pos_embed", "joint_role_embed")
    no_decay_keywords = ("bias", "norm", "pos", "token", "query", "logit_scale", "embed", "graph_weights", "graph_scale")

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


def get_sem_weight(epoch: int, warmup_epochs: int = 15, start_weight: float = 0.3) -> float:
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return 1.0
    return start_weight + (1.0 - start_weight) * (epoch / float(warmup_epochs))


def get_cross_modal_taper(epoch: int, total_epochs: int, taper_start_frac: float = 0.60, min_factor: float = 0.55) -> float:
    start_ep = int(total_epochs * taper_start_frac)
    if epoch < start_ep:
        return 1.0
    progress = min(1.0, float(epoch - start_ep) / float(max(1, total_epochs - start_ep)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_factor + (1.0 - min_factor) * cosine


def get_lr_lambda(epoch: int, total_epochs: int, lr_warmup_epochs: int = 10, min_lr_ratio: float = 0.02):
    if epoch < lr_warmup_epochs:
        return float(epoch + 1) / float(max(1, lr_warmup_epochs))
    progress = float(epoch - lr_warmup_epochs) / float(max(1, total_epochs - lr_warmup_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def get_ema_momentum(step: int, total_steps: int, base_m: float = 0.996, final_m: float = 0.9996) -> float:
    progress = min(1.0, float(step) / float(max(1, total_steps)))
    return final_m - (final_m - base_m) * 0.5 * (1.0 + math.cos(math.pi * progress))


def compute_module_grad_norms(model_raw: PGMTPhase1V3) -> dict:
    """Computes L2 grad norm per architectural branch for telemetry & zero-grad sniffing."""
    branches = {
        "enc": model_raw.kinematic_encoder,
        "pool": model_raw.temporal_pooler,
        "clip": model_raw.clip_temporal,
        "geo": model_raw.geo_head,
        "sem": model_raw.sem_head,
        "mamp": model_raw.mamp_decoder,
        "ssl": model_raw.ssl_projector,
        "vis": model_raw.fusion_projector,
    }
    norms = {}
    for k, mod in branches.items():
        sq = 0.0
        for p in mod.parameters():
            if p.requires_grad and p.grad is not None:
                sq += p.grad.detach().float().pow(2).sum().item()
        norms[k] = math.sqrt(sq)
    return norms


def load_cached_siglip_text_embeddings(device: torch.device, cache_path: str = None) -> torch.Tensor:
    """Loads frozen SigLIP-Large 120-class NTU text embeddings once on Rank 0 (with disk cache)."""
    if cache_path and os.path.exists(cache_path):
        return torch.load(cache_path, map_location="cpu", weights_only=True)
    from transformers import AutoTokenizer, SiglipTextModel
    from phase1.common import NTU120_CLASSES
    model_id = "google/siglip-large-patch16-384"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    txt_model = SiglipTextModel.from_pretrained(model_id, local_files_only=True).to(device).eval()
    prompts = [f"a photo of a person {name}" for name in NTU120_CLASSES]
    inp = tok(prompts, padding="max_length", truncation=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        t_emb = F.normalize(txt_model(**inp).pooler_output.float(), p=2, dim=-1, eps=1e-8).cpu()
    del txt_model, tok, inp
    torch.cuda.empty_cache()
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save(t_emb, cache_path)
    return t_emb  # (120, 1024) cpu


# =====================================================================
# UPGRADED LIVE VALIDATION PROBE (RANK 0, EVERY 5 EPOCHS)
# =====================================================================
@torch.inference_mode()
def run_validation_probe(
    model_raw: PGMTPhase1V3,
    shard_file: str,
    skeleton_dir: str,
    protocol: str,
    zsl_classes: int,
    window_size: int,
    device: torch.device,
    siglip_text_emb: torch.Tensor = None,
) -> dict:
    model_raw.eval()
    eval_proto = "xsub" if protocol == "all" else protocol
    shard_data = torch.load(shard_file, map_location="cpu", weights_only=True, mmap=True)

    ds_tr = NTURGBD_Phase1V3Dataset(
        shard_data=shard_data, skeleton_dir=skeleton_dir,
        protocol=eval_proto, split="train", zsl_classes=zsl_classes,
        window_size=window_size, skeleton_only=True, augment=False, return_dual_views=False,
    )
    ds_te = NTURGBD_Phase1V3Dataset(
        shard_data=shard_data, skeleton_dir=skeleton_dir,
        protocol=eval_proto, split="test", zsl_classes=0,
        window_size=window_size, skeleton_only=False, augment=False, return_dual_views=False,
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

                dv_g = F.normalize(g_sem_t[:, 4:6].mean(1) - g_sem_t[:, 0:2].mean(1), p=2, dim=-1, eps=1e-4)
                dv_v = F.normalize(v_sem[:, 4:6].mean(1) - v_sem[:, 0:2].mean(1), p=2, dim=-1, eps=1e-4)
                dv_g_l.append(dv_g.cpu())
                dv_v_l.append(dv_v.cpu())

                if b_idx < 2:
                    kin_nomot = kin.clone()
                    kin_nomot[:, :, 2] = 0.0
                    kin_nomot[:, :, 3] = 0.0
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, _, qg_nm = model_raw.encode_kinematics(kin_nomot, subject_mask=smask, return_backbone=True)
                    bb_nm = F.normalize(F.normalize(qg_nm.mean(dim=2).float(), p=2, dim=-1, eps=1e-8).mean(dim=1), p=2, dim=-1, eps=1e-8)
                    motion_drop_sum += (1.0 - (bb_c * bb_nm).sum(dim=-1)).sum().item()
                    motion_cnt += B

        out = {
            "bb": torch.cat(bb_l, dim=0),
            "t6": torch.cat(t6_l, dim=0),
            "sem": torch.cat(sem_l, dim=0),
            "fus": torch.cat(fus_l, dim=0),
            "y": torch.cat(y_l, dim=0),
        }
        if collect_visual:
            out["sem_pos_cos"] = sem_pos_sum / max(1, sem_cnt)
            out["dv_g"] = torch.cat(dv_g_l, dim=0)
            out["dv_v"] = torch.cat(dv_v_l, dim=0)
            out["motion_sensitivity"] = motion_drop_sum / max(1, motion_cnt)
            out["query_orth"] = q_orth_sum / max(1, q_orth_cnt)
        return out

    tr_out = _encode_split(tr_loader, collect_visual=False)
    te_out = _encode_split(te_loader, collect_visual=True)

    def _knn1(x_tr, y_tr, x_te, y_te):
        sim = torch.matmul(x_te.to(device), x_tr.to(device).T)
        nn_idx = sim.argmax(dim=1).cpu()
        return (y_tr[nn_idx] == y_te).float().mean().item() * 100.0

    knn_bb = _knn1(tr_out["bb"], tr_out["y"], te_out["bb"], te_out["y"])
    knn_t6 = _knn1(tr_out["t6"], tr_out["y"], te_out["t6"], te_out["y"])
    knn_fus = _knn1(tr_out["fus"], tr_out["y"], te_out["fus"], te_out["y"])

    zsl_120 = 0.0
    if siglip_text_emb is not None:
        sim_zsl = torch.matmul(te_out["sem"].to(device), siglip_text_emb.to(device).T)
        zsl_120 = (sim_zsl.argmax(dim=1).cpu() == te_out["y"]).float().mean().item() * 100.0

    n_d = min(256, te_out["dv_g"].shape[0])
    sim_d = torch.matmul(te_out["dv_g"][:n_d].to(device), te_out["dv_v"][:n_d].to(device).T)
    delta_r1 = (sim_d.argmax(dim=1).cpu() == torch.arange(n_d)).float().mean().item() * 100.0

    x_c = te_out["bb"][:512]
    svals = torch.linalg.svdvals(x_c - x_c.mean(dim=0, keepdim=True))
    p = (svals ** 2) / (svals ** 2).sum().clamp(min=1e-12)
    erank = math.exp(-(p * p.clamp(min=1e-12).log()).sum().item())

    del shard_data, ds_tr, ds_te, tr_loader, te_loader
    gc.collect()
    model_raw.train()

    return {
        "val_knn_backbone": knn_bb,
        "val_knn_temp6": knn_t6,
        "val_knn_fused": knn_fus,
        "val_zsl_120": zsl_120,
        "val_sem_pos_cos": te_out["sem_pos_cos"],
        "val_delta_r1_256": delta_r1,
        "val_motion_sens": te_out["motion_sensitivity"],
        "val_query_orth": te_out["query_orth"],
        "val_erank": erank,
    }


# =====================================================================
# SHARD TRAINING LOOP
# =====================================================================
LOSS_KEYS = ["ema_bb", "ema_geo", "ema_sem", "vicreg", "mamp", "orth", "sem_g", "delta", "geo_g", "geo_p", "tot"]


def train_shard(
    model,
    ema_teacher: KinematicEMATeacherV3,
    dataloader,
    optimizer,
    device,
    epoch: int,
    sem_weight: float,
    cm_taper: float,
    local_rank: int,
    global_step: int,
    total_steps: int,
    w_vis: int,
    loss_weights: dict,
    log_grad_every: int = 0,
):
    model.train()
    ema_teacher.eval()

    sums = {k: 0.0 for k in LOSS_KEYS}
    num_steps = 0
    last_grad_norms = None

    pbar = tqdm(
        dataloader, desc=f"  Ep {epoch + 1}", disable=(local_rank != 0),
        leave=False, ascii=True, mininterval=20.0, file=sys.stdout,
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
                with torch.no_grad():
                    ema_out = ema_teacher(kin_clean, subject_mask=mask_clean)

                outputs = model(input_dict, run_ssl_heavy=True, w_vis=w_vis)
                ssl_h = outputs["ssl_heavy"]

                l_ema_bb = compute_ema_backbone_loss(ssl_h, outputs["p_clip_mild"], ema_out)
                l_ema_geo, l_ema_sem = compute_ema_heads_losses(ssl_h, ema_out)
                l_vicreg = compute_vicreg_loss(ssl_h["z_clip"], outputs["z_clip_mild"], bb_clip=outputs["clip_repr_mild"])
                l_mamp = compute_mamp_v3_loss(ssl_h["pred_motion"], kin_heavy, mask_heavy, ssl_h["mamp_mask"])
                l_orth = compute_query_orth_loss(outputs["q_graph"])

                l_sem_g = compute_semantic_v3_loss(
                    outputs["info_nce_visual_sem"],
                    outputs["info_nce_graph_sem"],
                    outputs["logit_scale_sem"],
                    T=T,
                    alpha_soft=0.35,
                )
                l_delta = compute_temporal_delta_loss(
                    outputs["info_nce_visual_sem"],
                    outputs["info_nce_graph_sem"],
                    outputs["raw_dino_jts"],
                    outputs["info_nce_graph_geo"],
                    outputs["logit_scale_delta"],
                    T=T,
                )
                l_geo_g, l_geo_p = compute_geometric_v3_losses(
                    outputs["info_nce_visual_geo"],
                    outputs["info_nce_graph_geo"],
                    outputs["visual_geo_parts"],
                    outputs["graph_geo_parts"],
                    outputs["has_valid_subj"],
                    outputs["logit_scale_geo"],
                    outputs["logit_scale_part"],
                    T=T,
                )

                loss = (
                    loss_weights["ema_bb"] * l_ema_bb
                    + loss_weights["ema_heads"] * 0.5 * (l_ema_geo + l_ema_sem)
                    + loss_weights["vicreg"] * l_vicreg
                    + loss_weights["mamp"] * l_mamp
                    + loss_weights["orth"] * l_orth
                    + (loss_weights["sem"] * sem_weight * cm_taper) * l_sem_g
                    + (loss_weights["delta"] * sem_weight * cm_taper) * l_delta
                    + (loss_weights["geo_g"] * cm_taper) * l_geo_g
                    + (loss_weights["geo_p"] * cm_taper) * l_geo_p
                )

            if torch.isnan(loss) or torch.isinf(loss):
                logger.error(f"[!] FATAL: NaN/Inf loss on Rank {local_rank} at step {global_step}. Exiting cleanly.")
                cleanup_distributed()
                sys.exit(1)

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm) or grad_norm.item() == 0.0:
                logger.error(f"[!] FATAL: Invalid grad_norm ({grad_norm.item()}) on Rank {local_rank}. Exiting cleanly.")
                cleanup_distributed()
                sys.exit(1)

            if local_rank == 0 and (num_steps == 0 or (log_grad_every > 0 and (global_step + 1) % log_grad_every == 0)):
                last_grad_norms = compute_module_grad_norms(model.module)
                zero_branches = [k for k, v in last_grad_norms.items() if v == 0.0]
                if zero_branches:
                    logger.error(f"[!] FATAL: Zero gradient in branch(es) {zero_branches} at step {global_step}!")
                    cleanup_distributed()
                    sys.exit(1)

            optimizer.step()
            ema_m = get_ema_momentum(global_step, total_steps, base_m=0.996, final_m=0.9996)
            ema_teacher.update(model.module, momentum=ema_m)
            global_step += 1

        except RuntimeError as e:
            if "FATAL EXPLOSION" in str(e):
                logger.error(f"\n[!] DIAGNOSTIC TRIGGERED on Rank {local_rank}:\n{e}\n")
                cleanup_distributed()
                sys.exit(1)
            raise

        step_vals = {
            "ema_bb": l_ema_bb.item(), "ema_geo": l_ema_geo.item(), "ema_sem": l_ema_sem.item(),
            "vicreg": l_vicreg.item(), "mamp": l_mamp.item(), "orth": l_orth.item(),
            "sem_g": l_sem_g.item(), "delta": l_delta.item(), "geo_g": l_geo_g.item(),
            "geo_p": l_geo_p.item(), "tot": loss.item(),
        }
        for k in LOSS_KEYS:
            sums[k] += step_vals[k]
        num_steps += 1

    denom = max(1, num_steps)
    return {k: v / denom for k, v in sums.items()}, global_step, last_grad_norms


def main():
    parser = argparse.ArgumentParser(description="Isolated DS-GTA V3 DDP Trainer")
    parser.add_argument("--protocol", type=str, default="xsub", choices=["all", "xsub", "xset"])
    parser.add_argument("--zsl_classes", type=int, default=0, choices=[0, 10, 24])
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
    parser.add_argument("--save_dir", type=str, default="/nashome/nurul/PGMT_Code/checkpoints/phase1/ds_gta")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--debug_nan_hooks", action="store_true", help="Attach per-layer NaN/Inf hooks (adds CUDA sync overhead; use only for debugging)")
    args = parser.parse_args()

    local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    split_mode = "all" if args.protocol == "all" else "train"
    run_name = f"{args.protocol}_zsl{args.zsl_classes}"
    checkpoint_dir = os.path.join(args.save_dir, run_name)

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

    siglip_text_emb = None
    if local_rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        logger.info("=" * 84)
        logger.info(f"[*] DS-GTA V3 DDP Training: {run_name.upper()} | Split: {split_mode.upper()}")
        logger.info(
            f"[*] Epochs: {args.epochs} | Local BS: {args.batch_size} | W={args.window_size} (w_vis={args.w_vis}) | "
            f"LR: {args.lr} (Vis {args.vis_lr_mult}x)"
        )
        logger.info(f"[*] Loss Weights: {loss_weights}")
        logger.info(f"[*] Checkpoints: {checkpoint_dir}")
        logger.info("=" * 84)
        text_cache_path = os.path.join(args.save_dir, "siglip_ntu120_text_emb.pt")
        siglip_text_emb = load_cached_siglip_text_embeddings(device, cache_path=text_cache_path)
        logger.info(f"[*] Cached 120-class SigLIP text embeddings on Rank 0: {tuple(siglip_text_emb.shape)}")

    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        if local_rank == 0:
            logger.error(f"[!] No ntu_v2_shard_*.pt files in {args.feature_dir}")
        cleanup_distributed()
        sys.exit(1)

    model_raw = PGMTPhase1V3(
        vis_dim=1024, grid_tokens=36, window_size=args.window_size, stage1_pretraining=True
    ).to(device)
    model = DDP(model_raw, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    if args.debug_nan_hooks:
        model.module.register_nan_hooks()

    ema_teacher = KinematicEMATeacherV3(model.module).to(device)
    param_groups = build_param_groups(
        model.module, lr=args.lr, weight_decay=args.weight_decay, vis_lr_mult=args.vis_lr_mult
    )
    optimizer = optim.AdamW(param_groups)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: get_lr_lambda(ep, args.epochs, args.lr_warmup_epochs, min_lr_ratio=0.02),
    )

    approx_steps_per_ep = 445 if args.protocol == "all" else (248 if args.protocol == "xsub" else 214)
    total_steps = args.epochs * approx_steps_per_ep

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
            dataset = NTURGBD_Phase1V3Dataset(
                shard_data=shard_data, skeleton_dir=args.skeleton_dir,
                protocol=args.protocol, split=split_mode, zsl_classes=args.zsl_classes,
                window_size=args.window_size, augment=True, return_dual_views=True,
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
                val_metrics = run_validation_probe(
                    model_raw=model.module, shard_file=shard_files[0], skeleton_dir=args.skeleton_dir,
                    protocol=args.protocol, zsl_classes=args.zsl_classes, window_size=args.window_size,
                    device=device, siglip_text_emb=siglip_text_emb,
                )
                tag = "DIAG" if args.protocol == "all" else "VAL"
                logger.info(
                    f"[{tag} Ep {epoch + 1}] "
                    f"1-NN(BB): {val_metrics['val_knn_backbone']:.2f}% | "
                    f"1-NN(Temp6): {val_metrics['val_knn_temp6']:.2f}% | "
                    f"1-NN(Fused): {val_metrics['val_knn_fused']:.2f}% | "
                    f"ZSL120: {val_metrics['val_zsl_120']:.2f}% | "
                    f"SemPosCos: {val_metrics['val_sem_pos_cos']:.3f} | "
                    f"DeltaR@1: {val_metrics['val_delta_r1_256']:.1f}% | "
                    f"MotSens: {val_metrics['val_motion_sens']:.4f} | "
                    f"QOrth: {val_metrics['val_query_orth']:.3f} | "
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
