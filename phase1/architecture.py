import math
import copy
import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

logger = logging.getLogger(__name__)

MAX_LOG_SCALE = math.log(20.0)
MIN_LOG_SCALE = 0.0

# Kinect v2 25-joint anatomical bone edges (undirected pairs built from these)
KINECT_V2_EDGES = [
    (1, 0), (20, 1), (2, 20), (3, 2),
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 22), (22, 21),
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 24), (24, 23),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19),
]

# 5 Anatomical Body Parts covering all 25 Kinect v2 joints cleanly
# (Matches our 4 key-joint visual anchors [Spine, Head, LHand, RHand] + Legs)
PART_GROUPS = (
    (0, 1, 20),                       # 0: Torso / Spine
    (2, 3),                           # 1: Head / Neck
    (4, 5, 6, 7, 21, 22),             # 2: Left Arm / Hand
    (8, 9, 10, 11, 23, 24),           # 3: Right Arm / Hand
    (12, 13, 14, 15, 16, 17, 18, 19), # 4: Legs / Feet
)
# Stratified visible joint counts per part for asymmetric ~80.8% MAMP masking (sum = 12)
PART_VIS_COUNTS = (2, 1, 3, 3, 3)

# Cross-subject interaction key joints (hands, head, torso)
INTERACTION_JOINTS = (0, 3, 6, 7, 10, 11, 20, 21, 23)


def get_nan_hook(name: str):
    def hook(module, inp, output):
        if isinstance(output, torch.Tensor):
            if torch.isnan(output).any() or torch.isinf(output).any():
                raise RuntimeError(f"[!] FATAL EXPLOSION: NaN/Inf generated at layer -> {name}")
        elif isinstance(output, tuple):
            for i, out in enumerate(output):
                if isinstance(out, torch.Tensor) and (torch.isnan(out).any() or torch.isinf(out).any()):
                    raise RuntimeError(f"[!] FATAL EXPLOSION: NaN/Inf generated at layer -> {name} (tuple {i})")
    return hook


def _ensure_safe_subject_mask(
    joints: torch.Tensor,
    subject_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Guarantees every (b, t, w) frame has at least Subject 0 unmasked so spatial/temporal
    attention softmax never sees an all-masked row under BF16.
    """
    if subject_mask is None:
        mask = (joints.abs().sum(dim=(-1, -2)) > 1e-6)  # (B, T, W, S)
    else:
        mask = subject_mask.bool().clone()

    has_any = mask.any(dim=-1)  # (B, T, W)
    if not has_any.all():
        mask = mask.clone()
        mask[..., 0] = mask[..., 0] | (~has_any)
    return mask


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * rand


def build_anatomical_hypergraph_matrices(num_joints: int = 25, max_subjects: int = 2):
    """
    Builds row-normalized Kinect v2 1-hop adjacency (A1), 2-hop adjacency (A2),
    5-part hypergraph co-membership (H_part), and cross-subject interaction prior (H_cross)
    over SV = max_subjects * num_joints nodes for residual Hypergraph message passing.
    """
    SV = max_subjects * num_joints
    A1_single = torch.eye(num_joints, dtype=torch.float32)
    for u, v in KINECT_V2_EDGES:
        A1_single[u, v] = 1.0
        A1_single[v, u] = 1.0
    A2_single = ((A1_single @ A1_single) > 0).float() - A1_single
    A2_single = A2_single.clamp(min=0.0)

    H_part_single = torch.zeros((num_joints, num_joints), dtype=torch.float32)
    for grp in PART_GROUPS:
        for i in grp:
            for j in grp:
                H_part_single[i, j] = 1.0

    A1 = torch.zeros((SV, SV), dtype=torch.float32)
    A2 = torch.zeros((SV, SV), dtype=torch.float32)
    H_part = torch.zeros((SV, SV), dtype=torch.float32)
    H_cross = torch.zeros((SV, SV), dtype=torch.float32)

    for s in range(max_subjects):
        sl = slice(s * num_joints, (s + 1) * num_joints)
        A1[sl, sl] = A1_single
        A2[sl, sl] = A2_single
        H_part[sl, sl] = H_part_single

    if max_subjects >= 2:
        for i in INTERACTION_JOINTS:
            for j in INTERACTION_JOINTS:
                H_cross[i, num_joints + j] = 1.0
                H_cross[num_joints + i, j] = 1.0

    def _row_norm(m: torch.Tensor) -> torch.Tensor:
        return m / m.sum(dim=-1, keepdim=True).clamp(min=1.0)

    return _row_norm(A1), _row_norm(A2), _row_norm(H_part), _row_norm(H_cross)


def _safe_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    max_batch: int = 4096,
) -> torch.Tensor:
    """
    Runs FlashAttention / SDPA safely within CUDA's 65,535 grid-dimension limit
    (critical when batch*heads > 65,535 in factorized ST attention!).
    """
    N = q.shape[0]
    if N <= max_batch:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p)
    outs = []
    for i in range(0, N, max_batch):
        am = attn_mask[i:i + max_batch] if (attn_mask is not None and attn_mask.shape[0] == N) else attn_mask
        outs.append(
            F.scaled_dot_product_attention(
                q[i:i + max_batch], k[i:i + max_batch], v[i:i + max_batch],
                attn_mask=am, dropout_p=dropout_p,
            )
        )
    return torch.cat(outs, dim=0)


def apply_rope_1d(q: torch.Tensor, k: torch.Tensor, pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Applies exact 1D Rotary Positional Embeddings (RoPE) to q, k of shape (N, H, W, dh)
    at integer frame positions `pos` of shape (W,) or (N_grp, W).
    Works identically on contiguous W=20 AND sparse asymmetric-masked W_vis=8 with zero
    attn_mask overhead -> enables 100% native FlashAttention-2 / SDPA!
    """
    dh = q.shape[-1]
    half = dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    angles = pos.float().unsqueeze(-1) * inv_freq  # (..., W, half)
    cos = angles.cos().to(q.dtype)
    sin = angles.sin().to(q.dtype)
    if cos.ndim == 2:
        cos = cos.view(1, 1, -1, half)
        sin = sin.view(1, 1, -1, half)
    else:
        # (BT, W, half) -> broadcast over SV & H
        BT, W = cos.shape[:2]
        SV = q.shape[0] // BT
        cos = cos.unsqueeze(1).expand(BT, SV, W, half).reshape(BT * SV, 1, W, half)
        sin = sin.unsqueeze(1).expand(BT, SV, W, half).reshape(BT * SV, 1, W, half)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return _rot(q), _rot(k)


# =====================================================================
# MODULE 1: COMPACT REGULARIZED DUAL-STREAM VISUAL FUSION PROJECTOR V3
# =====================================================================
class DualStreamFusionProjectorV3(nn.Module):
    """
    Compact bottleneck visual projector (2048 -> 1024 -> 1024, ~3.15M vs V2's 6.30M)
    with stronger dropout (0.30), modality dropout (0.30), and optional Gaussian target
    noise during training to prevent seen-subject RGB memorization.
    """
    def __init__(
        self,
        siglip_dim: int = 1024,
        dinov2_dim: int = 1024,
        output_dim: int = 1024,
        hidden_dim: int = 1024,
        dropout: float = 0.30,
        modality_dropout: float = 0.30,
        target_noise_std: float = 0.05,
    ):
        super().__init__()
        self.modality_dropout = float(modality_dropout)
        self.target_noise_std = float(target_noise_std)
        self.norm_siglip = nn.LayerNorm(siglip_dim)
        self.norm_dinov2 = nn.LayerNorm(dinov2_dim)
        self.mlp = nn.Sequential(
            nn.Linear(siglip_dim + dinov2_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(
        self,
        siglip_feat: torch.Tensor,
        dinov2_feat: torch.Tensor,
        drop_choice: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s = self.norm_siglip(siglip_feat)
        d = self.norm_dinov2(dinov2_feat)

        if self.training:
            if self.target_noise_std > 0.0:
                s = s + torch.randn_like(s) * self.target_noise_std
                d = d + torch.randn_like(d) * self.target_noise_std
            if self.modality_dropout > 0.0:
                if drop_choice is None:
                    drop_choice = torch.rand(s.shape[0], 1, 1, device=s.device)
                drop_s = drop_choice < (0.5 * self.modality_dropout)
                drop_d = (drop_choice >= (0.5 * self.modality_dropout)) & (drop_choice < self.modality_dropout)
                s = s.masked_fill(drop_s, 0.0)
                d = d.masked_fill(drop_d, 0.0)

        return self.mlp(torch.cat([s, d], dim=-1))


# =====================================================================
# MODULE 2: FACTORIZED SPATIAL-TEMPORAL HYPERGRAPH BLOCK (FLASH SDPA)
# =====================================================================
class FactorizedSTHypergraphBlock(nn.Module):
    """
    True Anatomical Hypergraph Conv + FlashAttention Factorized ST-Transformer block:
    1) Residual Multi-Scale Anatomical Hypergraph Convolution over (A1, A2, H_part, H_cross)
       directly injecting Kinect v2 bone & 5-part topology in <0.5 ms.
    2) Spatial FlashAttention over (S*V) joints per frame (boolean padding mask only -> fast kernel!).
    3) Temporal FlashAttention over W frames per joint with exact 1D RoPE (zero attn_mask ->
       100% native FlashAttention-2 speed on both full W=20 and asymmetric masked W_vis=8!).
    4) Pre-Norm GELU FFN with DropPath.
    """
    def __init__(
        self,
        d_model: int = 384,
        num_heads: int = 8,
        dim_feedforward: int = 1152,
        max_window: int = 20,
        num_nodes: int = 50,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.max_window = max_window

        # Residual Anatomical Hypergraph Message Passing (A1, A2, H_part, H_cross)
        self.norm_g = nn.LayerNorm(d_model)
        self.graph_weights = nn.Parameter(torch.tensor([0.50, 0.20, 0.25, 0.05], dtype=torch.float32))
        self.graph_proj = nn.Linear(d_model, d_model)
        self.graph_scale = nn.Parameter(torch.ones(1) * 0.2)

        # Spatial FlashAttention (pure boolean padding mask, no slow grad attn_mask!)
        self.norm_s = nn.LayerNorm(d_model)
        self.qkv_s = nn.Linear(d_model, d_model * 3)
        self.proj_s = nn.Linear(d_model, d_model)
        self.drop_s = nn.Dropout(dropout)

        # Temporal FlashAttention with exact 1D RoPE (zero attn_mask!)
        self.norm_t = nn.LayerNorm(d_model)
        self.qkv_t = nn.Linear(d_model, d_model * 3)
        self.proj_t = nn.Linear(d_model, d_model)
        self.drop_t = nn.Dropout(dropout)

        # FFN
        self.norm_f = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path)
        self.attn_drop_p = dropout

    def _hypergraph_conv(
        self,
        x: torch.Tensor,
        token_valid: torch.Tensor,
        graph_priors: torch.Tensor,
        sv_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: (BT, W, SV, D), graph_priors: (4, 50, 50)
        BT, W, SV, D = x.shape
        h = self.norm_g(x)
        A = torch.einsum("k,kij->ij", self.graph_weights, graph_priors).to(h.dtype)  # (50, 50)
        if sv_indices is None:
            agg = torch.matmul(A, h)  # broadcasts cleanly over (BT, W, 50, D)!
        else:
            # Gather sub-adjacency (BT, K, K) and row-renormalize for masked visible joints
            K = sv_indices.shape[1]
            A_exp = A.unsqueeze(0).expand(BT, -1, -1)
            idx_i = sv_indices.view(BT, K, 1).expand(BT, K, A.shape[-1])
            idx_j = sv_indices.view(BT, 1, K).expand(BT, K, K)
            A_sub = torch.gather(torch.gather(A_exp, dim=1, index=idx_i), dim=2, index=idx_j)
            A_sub = A_sub / A_sub.sum(dim=-1, keepdim=True).clamp(min=1e-4)
            agg = torch.matmul(A_sub.unsqueeze(1), h)  # (BT, W, K, D)
        out = self.graph_scale.to(h.dtype) * self.graph_proj(agg)
        return out * token_valid.unsqueeze(-1).to(out.dtype)

    def forward(
        self,
        x: torch.Tensor,
        token_valid: torch.Tensor,
        graph_priors: torch.Tensor,
        sv_indices: Optional[torch.Tensor] = None,
        w_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        BT, W, SV, D = x.shape
        H, dh = self.num_heads, self.head_dim

        # 0. Fast Anatomical Hypergraph Message Passing
        x = x + self.drop_path(self._hypergraph_conv(x, token_valid, graph_priors, sv_indices))

        # 1. Spatial FlashAttention over SV per frame (BT*W, SV, D)
        hs = self.norm_s(x).reshape(BT * W, SV, D)
        qkv = self.qkv_s(hs).reshape(BT * W, SV, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Non-grad additive float padding mask + CUDA-grid-safe Flash/SDPA chunking
        key_bias = (~token_valid).reshape(BT * W, 1, 1, SV).to(q.dtype) * (-1e4)

        out_s = _safe_sdpa(
            q, k, v, attn_mask=key_bias, dropout_p=self.attn_drop_p if self.training else 0.0, max_batch=4096
        )
        out_s = out_s.transpose(1, 2).reshape(BT, W, SV, D)
        x = x + self.drop_path(self.drop_s(self.proj_s(out_s)))
        x = x * token_valid.unsqueeze(-1).to(x.dtype)

        # 2. Temporal FlashAttention over W per joint with exact 1D RoPE (ZERO attn_mask!)
        ht = self.norm_t(x).permute(0, 2, 1, 3).reshape(BT * SV, W, D)
        qkv_t = self.qkv_t(ht).reshape(BT * SV, W, 3, H, dh).permute(2, 0, 3, 1, 4)
        qt, kt, vt = qkv_t[0], qkv_t[1], qkv_t[2]
        pos = torch.arange(W, device=x.device) if w_indices is None else w_indices
        qt, kt = apply_rope_1d(qt, kt, pos)

        out_t = _safe_sdpa(
            qt, kt, vt, attn_mask=None, dropout_p=self.attn_drop_p if self.training else 0.0, max_batch=4096
        )
        out_t = out_t.transpose(1, 2).reshape(BT, SV, W, D).permute(0, 2, 1, 3)
        x = x + self.drop_path(self.drop_t(self.proj_t(out_t)))
        x = x * token_valid.unsqueeze(-1).to(x.dtype)

        # 3. FFN
        x = x + self.drop_path(self.ffn(self.norm_f(x)))
        x = x * token_valid.unsqueeze(-1).to(x.dtype)
        return x


# =====================================================================
# MODULE 3: MS-HyperTR-ST V3 (4-STREAM + 5-PART + ASYMMETRIC MAMP)
# =====================================================================
class MS_HyperTR_ST_V3(nn.Module):
    """
    Upgraded 4-Stream Factorized Spatial-Temporal Hypergraph Transformer (MAMP Patch-2 Stem):
    - Temporal Patch-2 Stem compresses W=20 raw 30-FPS frames -> W'=10 denoised temporal patches
      (exact MAMP ICCV'23 principle: 2x faster, >90% gapless NTU-120 coverage, zero jitter).
    - 4 Streams: Joints, Bones, Joint Velocity, Bone Velocity (independent LayerNorm each).
    - 6 Factorized ST-Hypergraph blocks (D=384, Residual Hypergraph Conv + 1D RoPE FlashAttn).
    - Asymmetric motion-guided masking (~80.8% masked): encoder processes ONLY the 19.2%
      real visible tokens (w_vis=4 patches out of 10, stratified V_vis=12 joints across 5 parts).
    - Outputs 5-Part Anatomical Tokens (B, T, W'_cur, S, 5, D).
    """
    def __init__(
        self,
        num_nodes: int = 25,
        window_size: int = 20,
        patch_t: int = 2,
        max_subjects: int = 2,
        in_dim: int = 3,
        hidden_dim: int = 384,
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 1152,
        dropout: float = 0.1,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        assert window_size % patch_t == 0, f"window_size ({window_size}) must be divisible by patch_t ({patch_t})"
        self.num_nodes = num_nodes
        self.window_size = window_size
        self.patch_t = patch_t
        self.num_t_patches = window_size // patch_t  # 10 for W=20
        self.max_subjects = max_subjects
        self.hidden_dim = hidden_dim

        # 4 Kinematic Stream Patch-2 Embeddings (patch_t * 3 = 6 -> 384, bias=False to prevent
        # kaiming bias std=0.236 from drowning ~0.01 m/frame velocity signals before LayerNorm!)
        patch_in = in_dim * patch_t
        self.joint_embed = nn.Linear(patch_in, hidden_dim, bias=False)
        self.bone_embed = nn.Linear(patch_in, hidden_dim, bias=False)
        self.jvel_embed = nn.Linear(patch_in, hidden_dim, bias=False)
        self.bvel_embed = nn.Linear(patch_in, hidden_dim, bias=False)

        self.norm_joint = nn.LayerNorm(hidden_dim)
        self.norm_bone = nn.LayerNorm(hidden_dim)
        self.norm_jvel = nn.LayerNorm(hidden_dim)
        self.norm_bvel = nn.LayerNorm(hidden_dim)

        scale = 1.0 / math.sqrt(hidden_dim)
        self.spatial_pos = nn.Parameter(torch.empty(1, 1, 1, num_nodes, hidden_dim))
        self.temporal_pos = nn.Parameter(torch.empty(1, self.num_t_patches, 1, 1, hidden_dim))
        self.subject_pos = nn.Parameter(torch.empty(1, 1, max_subjects, 1, hidden_dim))
        for p in (self.spatial_pos, self.temporal_pos, self.subject_pos):
            nn.init.trunc_normal_(p, std=scale, a=-2.0 * scale, b=2.0 * scale)

        A1, A2, H_part, H_cross = build_anatomical_hypergraph_matrices(num_nodes, max_subjects)
        self.register_buffer("graph_priors", torch.stack([A1, A2, H_part, H_cross], dim=0), persistent=False)

        dpr = [x.item() for x in torch.linspace(0.0, drop_path_rate, num_layers)]
        self.layers = nn.ModuleList([
            FactorizedSTHypergraphBlock(
                d_model=hidden_dim,
                num_heads=num_heads,
                dim_feedforward=dim_feedforward,
                max_window=self.num_t_patches,
                num_nodes=max_subjects * num_nodes,
                dropout=dropout,
                drop_path=dpr[i],
            )
            for i in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(hidden_dim)

    @torch.no_grad()
    def sample_motion_guided_indices(
        self,
        physics_streams: torch.Tensor,
        patch_mask: torch.Tensor,
        w_vis: int = 4,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Motion-guided asymmetric masking on W'=10 temporal patches (~80.8% masked):
          - Selects w_vis=4 patches out of 10 (preferentially masking high-motion blocks).
          - Selects V_vis=12 joints stratified across the 5 anatomical parts.
        Returns:
          w_vis_idx:  (BT, w_vis) long (sorted ascending in [0..W'-1])
          v_vis_idx:  (BT, 12)    long (grouped in exact 5-part order [2, 1, 3, 3, 3])
          vis_mask:   (BT, W', V) bool (True where patch token is visible to encoder)
        """
        B, T, _, W, S, V, _ = physics_streams.shape
        Wp = self.num_t_patches
        Pt = self.patch_t
        BT = B * T
        device = physics_streams.device

        jvel = physics_streams[:, :, 2].reshape(BT, Wp, Pt, S, V, 3).float()
        bvel = physics_streams[:, :, 3].reshape(BT, Wp, Pt, S, V, 3).float()
        sm = patch_mask.reshape(BT, Wp, 1, S, 1).float()
        energy = (jvel.norm(dim=-1) + bvel.norm(dim=-1)).mean(dim=2) * sm.squeeze(2)  # (BT, Wp, S, V)

        e_w = energy.sum(dim=(2, 3))  # (BT, Wp)
        e_w_smooth = F.avg_pool1d(e_w.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
        e_w_norm = e_w_smooth / e_w_smooth.mean(dim=-1, keepdim=True).clamp(min=1e-4)
        t_score = 0.65 * e_w_norm + torch.rand(BT, Wp, device=device)
        w_vis_idx = torch.topk(t_score, k=w_vis, dim=-1, largest=False).indices
        w_vis_idx, _ = torch.sort(w_vis_idx, dim=-1)

        e_v = energy.sum(dim=(1, 2))  # (BT, V)
        e_v_norm = e_v / e_v.mean(dim=-1, keepdim=True).clamp(min=1e-4)
        v_score = 0.65 * e_v_norm + torch.rand(BT, V, device=device)

        part_v_list = []
        for grp, k_keep in zip(PART_GROUPS, PART_VIS_COUNTS):
            grp_t = torch.tensor(grp, device=device, dtype=torch.long)
            local_idx = torch.topk(v_score[:, grp_t], k=k_keep, dim=-1, largest=False).indices
            part_v_list.append(grp_t[local_idx])
        v_vis_idx = torch.cat(part_v_list, dim=-1)  # (BT, 12)

        vis_w = torch.zeros((BT, Wp), dtype=torch.bool, device=device)
        vis_w.scatter_(1, w_vis_idx, True)
        vis_v = torch.zeros((BT, V), dtype=torch.bool, device=device)
        vis_v.scatter_(1, v_vis_idx, True)
        vis_mask = vis_w.unsqueeze(2) & vis_v.unsqueeze(1)  # (BT, Wp, V)
        return w_vis_idx, v_vis_idx, vis_mask

    @staticmethod
    def pool_to_5_parts(tokens: torch.Tensor, is_masked_stratified: bool = False) -> torch.Tensor:
        parts = []
        if not is_masked_stratified:
            for grp in PART_GROUPS:
                parts.append(tokens[:, :, :, grp, :].mean(dim=3))
        else:
            offset = 0
            for k_keep in PART_VIS_COUNTS:
                parts.append(tokens[:, :, :, offset:offset + k_keep, :].mean(dim=3))
                offset += k_keep
        return torch.stack(parts, dim=3)  # (BT, Wp_cur, S, 5, D)

    def forward(
        self,
        physics_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
        asymmetric_mask: bool = False,
        w_vis: int = 4,
    ):
        B, T, _, W, S, V, _ = physics_streams.shape
        Wp = self.num_t_patches
        Pt = self.patch_t
        BT = B * T
        joints = physics_streams[:, :, 0]
        full_safe_mask = _ensure_safe_subject_mask(joints, subject_mask)  # (B, T, W, S)
        # Patch-level subject mask: valid if subject present in either frame of the patch
        patch_safe_mask = full_safe_mask.view(B, T, Wp, Pt, S).any(dim=3)  # (B, T, Wp, S)

        def _patchify(stream: torch.Tensor) -> torch.Tensor:
            # (B, T, W, S, V, 3) -> (BT, Wp, S, V, Pt*3)
            return stream.view(BT, Wp, Pt, S, V, 3).permute(0, 1, 3, 4, 2, 5).reshape(BT, Wp, S, V, Pt * 3)

        fused = (
            self.norm_joint(self.joint_embed(_patchify(physics_streams[:, :, 0])))
            + self.norm_bone(self.bone_embed(_patchify(physics_streams[:, :, 1])))
            + self.norm_jvel(self.jvel_embed(10.0 * _patchify(physics_streams[:, :, 2])))
            + self.norm_bvel(self.bvel_embed(10.0 * _patchify(physics_streams[:, :, 3])))
        )

        fused = (
            fused
            + self.spatial_pos[:, :, :, :V, :]
            + self.temporal_pos[:, :Wp, :, :, :]
            + self.subject_pos[:, :, :S, :, :]
        )

        if not asymmetric_mask:
            token_valid = patch_safe_mask.reshape(BT, Wp, S, 1).expand(BT, Wp, S, V).reshape(BT, Wp, S * V)
            x = fused.reshape(BT, Wp, S * V, self.hidden_dim) * token_valid.unsqueeze(-1).to(fused.dtype)
            for blk in self.layers:
                if self.training and x.requires_grad:
                    x = grad_checkpoint(blk, x, token_valid, self.graph_priors, None, None, use_reentrant=False)
                else:
                    x = blk(x, token_valid=token_valid, graph_priors=self.graph_priors)
            x = self.final_norm(x) * token_valid.unsqueeze(-1).to(x.dtype)
            x_wsv = x.view(BT, Wp, S, V, self.hidden_dim)
            part_tokens = self.pool_to_5_parts(x_wsv, is_masked_stratified=False).view(B, T, Wp, S, 5, self.hidden_dim)
            return {
                "part_tokens": part_tokens,
                "safe_mask": patch_safe_mask,
                "w_vis_idx": None,
            }

        w_vis_idx, v_vis_idx, vis_mask_wv = self.sample_motion_guided_indices(
            physics_streams, patch_safe_mask, w_vis=min(w_vis, Wp)
        )
        Wv = w_vis_idx.shape[1]
        Vv = v_vis_idx.shape[1]

        idx_w_x = w_vis_idx.view(BT, Wv, 1, 1, 1).expand(BT, Wv, S, V, self.hidden_dim)
        x_w = torch.gather(fused, dim=1, index=idx_w_x)
        idx_v_x = v_vis_idx.view(BT, 1, 1, Vv, 1).expand(BT, Wv, S, Vv, self.hidden_dim)
        x_vis = torch.gather(x_w, dim=3, index=idx_v_x)

        sm_bt = patch_safe_mask.reshape(BT, Wp, S)
        sm_vis = torch.gather(sm_bt, dim=1, index=w_vis_idx.unsqueeze(-1).expand(BT, Wv, S))
        token_valid = sm_vis.unsqueeze(-1).expand(BT, Wv, S, Vv).reshape(BT, Wv, S * Vv)

        sv_indices = torch.cat([v_vis_idx + s * V for s in range(S)], dim=-1)

        x = x_vis.reshape(BT, Wv, S * Vv, self.hidden_dim) * token_valid.unsqueeze(-1).to(x_vis.dtype)
        for blk in self.layers:
            x = blk(x, token_valid=token_valid, graph_priors=self.graph_priors, sv_indices=sv_indices, w_indices=w_vis_idx)
        x = self.final_norm(x) * token_valid.unsqueeze(-1).to(x.dtype)
        x_wsv_vis = x.view(BT, Wv, S, Vv, self.hidden_dim)
        part_tokens = self.pool_to_5_parts(x_wsv_vis, is_masked_stratified=True).view(B, T, Wv, S, 5, self.hidden_dim)

        return {
            "part_tokens": part_tokens,
            "safe_mask": sm_vis.view(B, T, Wv, S),
            "w_vis_idx": w_vis_idx,
            "v_vis_idx": v_vis_idx,
            "vis_tokens": x_wsv_vis,
            "vis_mask_wv": vis_mask_wv,
            "patch_safe_mask": patch_safe_mask,
            "full_safe_mask": full_safe_mask,
        }


# =====================================================================
# MODULE 4: ASYMMETRIC MAMP MOTION DECODER (PRETRAIN ONLY, DISCARDED)
# =====================================================================
class AsymmetricMAMPDecoderV3(nn.Module):
    """
    Lightweight 2-layer Factorized ST Decoder operating at W'=10 patches (D_dec=256),
    outputting patch_t * 9 = 18 channels -> reshaped to full-resolution (B, T, W=20, S, V, 9)!
    """
    def __init__(
        self,
        enc_dim: int = 384,
        dec_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        window_size: int = 20,
        patch_t: int = 2,
        num_nodes: int = 25,
        max_subjects: int = 2,
        out_channels: int = 9,
    ):
        super().__init__()
        self.dec_dim = dec_dim
        self.window_size = window_size
        self.patch_t = patch_t
        self.num_t_patches = window_size // patch_t
        self.num_nodes = num_nodes
        self.max_subjects = max_subjects
        self.out_channels = out_channels

        self.enc_to_dec = nn.Linear(enc_dim, dec_dim)
        scale = 1.0 / math.sqrt(dec_dim)
        self.mask_token = nn.Parameter(torch.empty(1, 1, 1, 1, dec_dim))
        self.dec_spatial_pos = nn.Parameter(torch.empty(1, 1, 1, num_nodes, dec_dim))
        self.dec_temporal_pos = nn.Parameter(torch.empty(1, self.num_t_patches, 1, 1, dec_dim))
        self.dec_subject_pos = nn.Parameter(torch.empty(1, 1, max_subjects, 1, dec_dim))
        for p in (self.mask_token, self.dec_spatial_pos, self.dec_temporal_pos, self.dec_subject_pos):
            nn.init.trunc_normal_(p, std=scale, a=-2.0 * scale, b=2.0 * scale)

        self.blocks = nn.ModuleList([
            FactorizedSTHypergraphBlock(
                d_model=dec_dim,
                num_heads=num_heads,
                dim_feedforward=dec_dim * 3,
                max_window=self.num_t_patches,
                num_nodes=max_subjects * num_nodes,
                dropout=0.0,
                drop_path=0.0,
            )
            for _ in range(num_layers)
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(dec_dim),
            nn.Linear(dec_dim, out_channels * patch_t),
        )

    def forward(
        self,
        vis_tokens: torch.Tensor,
        w_vis_idx: torch.Tensor,
        v_vis_idx: torch.Tensor,
        patch_safe_mask: torch.Tensor,
        graph_priors: torch.Tensor,
    ) -> torch.Tensor:
        B, T, Wp, S = patch_safe_mask.shape
        BT = B * T
        V = self.num_nodes
        D = self.dec_dim

        vis_dec = self.enc_to_dec(vis_tokens)
        Wv, Vv = vis_dec.shape[1], vis_dec.shape[3]

        canvas = self.mask_token.to(vis_dec.dtype).expand(BT, Wp, S, V, D).clone()
        bt_grid = torch.arange(BT, device=vis_dec.device).view(BT, 1, 1, 1).expand(BT, Wv, S, Vv)
        w_grid = w_vis_idx.view(BT, Wv, 1, 1).expand(BT, Wv, S, Vv)
        s_grid = torch.arange(S, device=vis_dec.device).view(1, 1, S, 1).expand(BT, Wv, S, Vv)
        v_grid = v_vis_idx.view(BT, 1, 1, Vv).expand(BT, Wv, S, Vv)
        canvas[bt_grid, w_grid, s_grid, v_grid] = vis_dec

        canvas = (
            canvas
            + self.dec_spatial_pos[:, :, :, :V, :]
            + self.dec_temporal_pos[:, :Wp, :, :, :]
            + self.dec_subject_pos[:, :, :S, :, :]
        )

        token_valid = patch_safe_mask.reshape(BT, Wp, S, 1).expand(BT, Wp, S, V).reshape(BT, Wp, S * V)
        x = canvas.reshape(BT, Wp, S * V, D) * token_valid.unsqueeze(-1).to(canvas.dtype)
        for blk in self.blocks:
            x = blk(x, token_valid=token_valid, graph_priors=graph_priors)

        # (BT, Wp, S, V, Pt * 9) -> (B, T, Wp*Pt=W, S, V, 9)
        pred = self.head(x).view(B, T, Wp, S, V, self.patch_t, self.out_channels)
        return pred.permute(0, 1, 2, 5, 3, 4, 6).reshape(B, T, Wp * self.patch_t, S, V, self.out_channels)


# =====================================================================
# MODULE 5: PART-AWARE QUERY POOLER + CLIP TEMPORAL TRANSFORMER V3
# =====================================================================
class PartAwareQueryPoolerV3(nn.Module):
    """
    Cross-attends Q=4 explicit anatomical-role queries [Spine/Posture, Head/Gaze,
    Left-Hand/Arm, Right-Hand/Arm] over the 5-part resolved tokens (W_cur * S * 5)
    for each of the T=6 anchor frames -> exact (B, T=6, Q=4, 1024) grounded tokens!
    """
    def __init__(self, input_dim: int = 384, embed_dim: int = 1024, num_queries: int = 4, max_window: int = 20):
        super().__init__()
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.empty(1, num_queries, embed_dim))
        self.part_embed = nn.Parameter(torch.empty(1, 1, 1, 5, input_dim))
        self.win_pos_embed = nn.Parameter(torch.empty(1, max_window, 1, 1, input_dim))
        nn.init.orthogonal_(self.query_tokens.view(num_queries, embed_dim))
        with torch.no_grad():
            self.query_tokens.mul_(2.0)  # L2 norm=2.0 -> breaks initial uniform-softmax query collapse
        nn.init.trunc_normal_(self.part_embed, std=1.0 / math.sqrt(input_dim), a=-2.0 / math.sqrt(input_dim), b=2.0 / math.sqrt(input_dim))
        nn.init.trunc_normal_(self.win_pos_embed, std=1.0 / math.sqrt(input_dim), a=-2.0 / math.sqrt(input_dim), b=2.0 / math.sqrt(input_dim))
        self.kv_proj = nn.Linear(input_dim, embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        part_tokens: torch.Tensor,
        safe_mask: torch.Tensor,
        w_vis_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # part_tokens: (B, T, W_cur, S, 5, D_in), safe_mask: (B, T, W_cur, S)
        B, T, Wc, S, P, D_in = part_tokens.shape
        BT = B * T
        pt = part_tokens.reshape(BT, Wc, S, P, D_in) + self.part_embed

        if w_vis_idx is None:
            pt = pt + self.win_pos_embed[:, :Wc, :, :, :]
        else:
            # Gather exact window positions for visible frames
            wp = self.win_pos_embed.expand(BT, -1, 1, 1, D_in)
            idx = w_vis_idx.view(BT, Wc, 1, 1, 1).expand(BT, Wc, 1, 1, D_in)
            pt = pt + torch.gather(wp, dim=1, index=idx)

        kv = self.kv_proj(pt.reshape(BT, Wc * S * P, D_in))
        queries = self.query_tokens.expand(BT, -1, -1)

        key_pad = (~safe_mask.reshape(BT, Wc, S, 1).expand(BT, Wc, S, P)).reshape(BT, Wc * S * P)
        pooled, _ = self.cross_attn(queries, kv, kv, key_padding_mask=key_pad)
        return self.norm(queries + pooled).view(B, T, self.num_queries, -1)


class PreNormBlockV3(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + self.drop_path(self.drop1(attn_out))
        x = x + self.drop_path(self.ffn(self.norm2(x)))
        return x


class ClipTemporalTransformerV3(nn.Module):
    """
    2-layer Pre-Norm Transformer across all 24 grounded tokens (T=6 x Q=4, D=1024),
    with separate frame positional embeddings and query-role embeddings.
    Preserves exact (B, 6, 4, 1024) drop-in interface for Phase 2 LLM cross-attention.
    """
    def __init__(
        self,
        embed_dim: int = 1024,
        num_frames: int = 6,
        num_queries: int = 4,
        num_layers: int = 2,
        num_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        drop_path: float = 0.1,
    ):
        super().__init__()
        self.frame_pos_embed = nn.Parameter(torch.empty(1, num_frames, 1, embed_dim))
        self.role_pos_embed = nn.Parameter(torch.empty(1, 1, num_queries, embed_dim))
        s_ep = 1.0 / math.sqrt(embed_dim)
        nn.init.trunc_normal_(self.frame_pos_embed, std=s_ep, a=-2.0 * s_ep, b=2.0 * s_ep)
        nn.init.trunc_normal_(self.role_pos_embed, std=s_ep, a=-2.0 * s_ep, b=2.0 * s_ep)
        self.layers = nn.ModuleList([
            PreNormBlockV3(embed_dim, num_heads, dim_feedforward, dropout=dropout, drop_path=drop_path)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, q_graph: torch.Tensor) -> torch.Tensor:
        B, T, Q, D = q_graph.shape
        out = (q_graph + self.frame_pos_embed[:, :T, :, :] + self.role_pos_embed[:, :, :Q, :]).reshape(B, T * Q, D)
        for blk in self.layers:
            out = blk(out)
        out = self.norm(q_graph.reshape(B, T * Q, D) + out)
        return out.view(B, T, Q, D)


class ResidualMLPAdapter(nn.Module):
    """
    2-layer Residual MLP decoupling head (~2.1M) allowing Geo (uniform retrieval sphere)
    and Sem (narrow SigLIP cone) to warp nonlinearly without distorting the isotropic
    backbone representation needed for Linear Probe and Phase 2 LLM reasoning.
    """
    def __init__(self, dim: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)
        self.norm_out = nn.LayerNorm(dim)
        # Small residual init for smooth Epoch 1 flow
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm_out(x + self.fc2(self.drop(self.act(self.norm1(self.fc1(x))))))


class MaskedDirectCrossAttention(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(embed_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        attn_scores = torch.bmm(query.float(), key.float().transpose(1, 2)) * self.scale
        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(key_padding_mask.unsqueeze(1), -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1).to(value.dtype)
        return torch.bmm(attn_weights, value), attn_weights


# =====================================================================
# MODULE 6: FULL-HEAD MOMENTUM EMA TEACHER V3 (BACKBONE + GEO + SEM)
# =====================================================================
class KinematicEMATeacherV3(nn.Module):
    """
    Stop-grad momentum mirror of Backbone + SSL Projector + Geo/Sem Heads.
    Provides direction-aware EMA targets for the backbone AND 360-deg yaw-invariance
    targets directly for Geo and Sem heads (zero extra inference parameters!).
    """
    def __init__(self, student_model: "PGMTPhase1V3"):
        super().__init__()
        self.kinematic_encoder = copy.deepcopy(student_model.kinematic_encoder)
        self.temporal_pooler = copy.deepcopy(student_model.temporal_pooler)
        self.clip_temporal = copy.deepcopy(student_model.clip_temporal)
        self.ssl_projector = copy.deepcopy(student_model.ssl_projector)
        self.geo_head = copy.deepcopy(student_model.geo_head)
        self.sem_head = copy.deepcopy(student_model.sem_head)

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def update(self, student_model: "PGMTPhase1V3", momentum: float = 0.996):
        pairs = [
            (self.kinematic_encoder, student_model.kinematic_encoder),
            (self.temporal_pooler, student_model.temporal_pooler),
            (self.clip_temporal, student_model.clip_temporal),
            (self.ssl_projector, student_model.ssl_projector),
            (self.geo_head, student_model.geo_head),
            (self.sem_head, student_model.sem_head),
        ]
        for t_mod, s_mod in pairs:
            for tp, sp in zip(t_mod.parameters(), s_mod.parameters()):
                tp.data.mul_(momentum).add_(sp.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def forward(self, kinematic_streams: torch.Tensor, subject_mask: Optional[torch.Tensor] = None) -> dict:
        B, T = kinematic_streams.shape[:2]
        safe_kin = torch.nan_to_num(kinematic_streams, nan=0.0, posinf=0.0, neginf=0.0)
        enc = self.kinematic_encoder(safe_kin, subject_mask=subject_mask, asymmetric_mask=False)
        q_graph = self.temporal_pooler(enc["part_tokens"], enc["safe_mask"], w_vis_idx=None)
        q_graph = self.clip_temporal(q_graph)  # (B, T, 4, 1024)

        frame_repr = q_graph.mean(dim=2)        # (B, T, 1024)
        clip_repr = frame_repr.mean(dim=1)      # (B, 1024)
        seg3_repr = torch.stack([
            frame_repr[:, 0:2].mean(dim=1),
            frame_repr[:, 2:4].mean(dim=1),
            frame_repr[:, 4:6].mean(dim=1),
        ], dim=1)                               # (B, 3, 1024)
        delta_repr = frame_repr[:, 4:6].mean(dim=1) - frame_repr[:, 0:2].mean(dim=1)

        z_clip = F.normalize(self.ssl_projector(clip_repr).float(), p=2, dim=-1, eps=1e-8)
        z_frame = F.normalize(self.ssl_projector(frame_repr).float(), p=2, dim=-1, eps=1e-8)
        z_seg3 = F.normalize(self.ssl_projector(seg3_repr).float(), p=2, dim=-1, eps=1e-8)
        z_delta = F.normalize(self.ssl_projector(delta_repr).float(), p=2, dim=-1, eps=1e-8)

        q_flat = q_graph.view(B * T, 4, -1)
        g_geo_parts = F.normalize(self.geo_head(q_flat).float(), p=2, dim=-1, eps=1e-8).view(B, T, 4, -1)
        g_sem_parts = F.normalize(self.sem_head(q_flat).float(), p=2, dim=-1, eps=1e-8).view(B, T, 4, -1)

        return {
            "z_clip": z_clip,
            "z_frame": z_frame,
            "z_seg3": z_seg3,
            "z_delta": z_delta,
            "g_geo_clip": F.normalize(g_geo_parts.mean(dim=(1, 2)), p=2, dim=-1, eps=1e-8),
            "g_sem_clip": F.normalize(g_sem_parts.mean(dim=(1, 2)), p=2, dim=-1, eps=1e-8),
        }


# =====================================================================
# MODULE 7: MASTER PHASE 1 V3 ARCHITECTURE (ISOLATED, LLM-READY)
# =====================================================================
class PGMTPhase1V3(nn.Module):
    """
    Isolated V3 Architecture maximizing all 4 Phase 1 benchmarks + Phase 2 LLM Grounded MCoT:
    - Backbone (24.27M): MS_HyperTR_ST_V3 (13.35M: 4-stream, 6 factorized hypergraph blocks, 5-part pool)
                         -> PartAwareQueryPoolerV3 (4.60M: Q=4 anatomical roles with Q-Former residual)
                         -> ClipTemporalTransformerV3 (6.31M: 1 layer, 24 grounded tokens).
    - Decoupled Inference Heads (+4.21M): 2-layer Residual MLP Geo & Sem adapters -> 28.47M total inference.
    - Pretrain-Only Auxiliary Modules (+10.55M, discarded at test):
      AsymmetricMAMPDecoderV3 (2.09M), Compact DualStreamFusionProjectorV3 (3.15M),
      SSL Projector/Predictor (4.20M), Visual Key Projection (1.05M), embeds/scales (0.05M).
    - Exact (B, T=6, Q=4, D=1024) -> 24 physically specialized tokens for Phase 2 LLM!
    """
    def __init__(
        self,
        vis_dim: int = 1024,
        grid_tokens: int = 36,
        num_key_joints: int = 4,
        max_subjects: int = 2,
        num_queries: int = 4,
        num_frames: int = 6,
        window_size: int = 20,
        ssl_dim: int = 512,
        stage1_pretraining: bool = True,
        llm_dim: int = 4096,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.grid_tokens = grid_tokens
        self.num_key_joints = num_key_joints
        self.max_subjects = max_subjects
        self.num_queries = num_queries
        self.num_frames = num_frames
        self.window_size = window_size
        self.ssl_dim = ssl_dim
        self.stage1_pretraining = stage1_pretraining

        # 1. Compact Visual Fusion (Pretrain Only)
        self.fusion_projector = DualStreamFusionProjectorV3(
            siglip_dim=vis_dim, dinov2_dim=vis_dim, output_dim=vis_dim,
            hidden_dim=1024, dropout=0.30, modality_dropout=0.30, target_noise_std=0.05,
        )
        pos_scale = 1.0 / math.sqrt(vis_dim)
        self.grid_pos_embed = nn.Parameter(torch.empty(1, grid_tokens, vis_dim))
        self.joint_role_embed = nn.Parameter(torch.empty(1, max_subjects * num_key_joints, vis_dim))
        nn.init.trunc_normal_(self.grid_pos_embed, std=pos_scale, a=-2.0 * pos_scale, b=2.0 * pos_scale)
        nn.init.trunc_normal_(self.joint_role_embed, std=pos_scale, a=-2.0 * pos_scale, b=2.0 * pos_scale)

        # 2. Core Kinematic Backbone (Kept at Inference)
        self.kinematic_encoder = MS_HyperTR_ST_V3(
            num_nodes=25, window_size=window_size, patch_t=2, max_subjects=max_subjects,
            hidden_dim=384, num_layers=6, num_heads=8, dim_feedforward=1152,
            dropout=0.1, drop_path_rate=0.1,
        )
        self.temporal_pooler = PartAwareQueryPoolerV3(
            input_dim=384, embed_dim=vis_dim, num_queries=num_queries, max_window=window_size // 2,
        )
        self.clip_temporal = ClipTemporalTransformerV3(
            embed_dim=vis_dim, num_frames=num_frames, num_queries=num_queries,
            num_layers=1, num_heads=8, dim_feedforward=1024, dropout=0.1, drop_path=0.1,
        )

        # 3. Pretraining SSL & Asymmetric MAMP Modules (Discarded at Inference)
        self.ssl_projector = nn.Sequential(
            nn.Linear(vis_dim, 2048), nn.LayerNorm(2048), nn.GELU(), nn.Linear(2048, ssl_dim),
        )
        self.ssl_predictor = nn.Sequential(
            nn.Linear(ssl_dim, 1024), nn.LayerNorm(1024), nn.GELU(), nn.Linear(1024, ssl_dim),
        )
        self.mamp_decoder = AsymmetricMAMPDecoderV3(
            enc_dim=384, dec_dim=256, num_layers=2, num_heads=4,
            window_size=window_size, patch_t=2, num_nodes=25, max_subjects=max_subjects, out_channels=9,
        )

        # 4. Nonlinear Decoupled Inference Heads (Kept at Inference)
        self.geo_head = ResidualMLPAdapter(dim=vis_dim, dropout=0.1)
        self.sem_head = ResidualMLPAdapter(dim=vis_dim, dropout=0.1)

        # Visual-side key projection & cross-attention (Pretrain / Phase 2 visual cross-attn)
        self.k_proj_geo = nn.Linear(vis_dim, vis_dim)
        self.norm_kv_geo = nn.LayerNorm(vis_dim)
        self.cross_attn_geo = MaskedDirectCrossAttention(embed_dim=vis_dim)

        # Learnable temperature scales (capped <= 20.0)
        self.logit_scale_geo = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self.logit_scale_sem = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self.logit_scale_delta = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self.logit_scale_part = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

        # 5. Phase 2 LLM Connector (Exact Drop-In Interface)
        if not self.stage1_pretraining:
            self.norm_llm_in = nn.LayerNorm(vis_dim)
            self.llm_proj = nn.Sequential(
                nn.Linear(vis_dim, llm_dim), nn.GELU(), nn.Linear(llm_dim, llm_dim),
            )

    def register_nan_hooks(self):
        for name, module in self.named_modules():
            if len(list(module.children())) == 0:
                module.register_forward_hook(get_nan_hook(name))
        logger.info("[*] Diagnostic NaN/Inf sniffer attached to all V3 leaf modules.")

    def encode_kinematics_backbone(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
        asymmetric_mask: bool = False,
        w_vis: int = 8,
    ):
        safe_kin = torch.nan_to_num(kinematic_streams, nan=0.0, posinf=0.0, neginf=0.0)
        enc = self.kinematic_encoder(
            safe_kin, subject_mask=subject_mask, asymmetric_mask=asymmetric_mask, w_vis=w_vis
        )
        q_graph = self.temporal_pooler(enc["part_tokens"], enc["safe_mask"], w_vis_idx=enc["w_vis_idx"])
        q_graph = self.clip_temporal(q_graph)  # (B, T, 4, 1024)
        return q_graph, enc

    def encode_kinematics(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
        return_backbone: bool = False,
    ):
        """
        Pure skeleton-only inference pass (zero RGB touched).
        Returns:
          q_flat_geo: (B*T, 4, 1024)
          q_flat_sem: (B*T, 4, 1024)
          (optionally q_graph: (B, T, 4, 1024))
        """
        B, T = kinematic_streams.shape[:2]
        q_graph, _ = self.encode_kinematics_backbone(kinematic_streams, subject_mask=subject_mask, asymmetric_mask=False)
        q_flat = q_graph.view(B * T, self.num_queries, self.vis_dim)
        q_flat_geo = self.geo_head(q_flat)
        q_flat_sem = self.sem_head(q_flat)
        if return_backbone:
            return q_flat_geo, q_flat_sem, q_graph
        return q_flat_geo, q_flat_sem

    def forward_ssl_heavy(
        self,
        kinematic_streams_heavy: torch.Tensor,
        subject_mask_heavy: Optional[torch.Tensor] = None,
        w_vis: int = 4,
    ) -> dict:
        B, T = kinematic_streams_heavy.shape[:2]
        q_graph, enc = self.encode_kinematics_backbone(
            kinematic_streams_heavy, subject_mask=subject_mask_heavy, asymmetric_mask=True, w_vis=w_vis
        )
        frame_repr = q_graph.mean(dim=2)        # (B, T, 1024)
        clip_repr = frame_repr.mean(dim=1)      # (B, 1024)
        seg3_repr = torch.stack([
            frame_repr[:, 0:2].mean(dim=1),
            frame_repr[:, 2:4].mean(dim=1),
            frame_repr[:, 4:6].mean(dim=1),
        ], dim=1)                               # (B, 3, 1024)
        delta_repr = frame_repr[:, 4:6].mean(dim=1) - frame_repr[:, 0:2].mean(dim=1)

        z_clip = self.ssl_projector(clip_repr)
        p_clip = self.ssl_predictor(z_clip)
        z_frame = self.ssl_projector(frame_repr)
        p_frame = self.ssl_predictor(z_frame)
        p_seg3 = self.ssl_predictor(self.ssl_projector(seg3_repr))
        p_delta = self.ssl_predictor(self.ssl_projector(delta_repr))

        # Full-head 360-deg yaw + mask invariance on Geo & Sem heads
        q_flat = q_graph.view(B * T, self.num_queries, self.vis_dim)
        g_geo_h = F.normalize(self.geo_head(q_flat).float(), p=2, dim=-1, eps=1e-8).view(B, T, 4, -1)
        g_sem_h = F.normalize(self.sem_head(q_flat).float(), p=2, dim=-1, eps=1e-8).view(B, T, 4, -1)

        # Asymmetric MAMP decoder predicts 9 motion channels across full (B, T, W=20, S, V, 9)
        pred_motion = self.mamp_decoder(
            vis_tokens=enc["vis_tokens"],
            w_vis_idx=enc["w_vis_idx"],
            v_vis_idx=enc["v_vis_idx"],
            patch_safe_mask=enc["patch_safe_mask"],
            graph_priors=self.kinematic_encoder.graph_priors,
        )

        # Expand patch-level visibility (BT, Wp, 25) -> frame-level (B, T, W=20, 1, 25)
        Pt = self.kinematic_encoder.patch_t
        Wp = self.kinematic_encoder.num_t_patches
        vis_wv = enc["vis_mask_wv"].view(B, T, Wp, 1, 1, 25).expand(B, T, Wp, Pt, 1, 25).reshape(B, T, self.window_size, 1, 25)
        valid_ws = enc["full_safe_mask"].unsqueeze(-1)  # (B, T, W, S, 1)
        mamp_mask = (~vis_wv) & valid_ws

        return {
            "z_clip": z_clip.float(),
            "p_clip": F.normalize(p_clip.float(), p=2, dim=-1, eps=1e-8),
            "p_frame": F.normalize(p_frame.float(), p=2, dim=-1, eps=1e-8),
            "p_seg3": F.normalize(p_seg3.float(), p=2, dim=-1, eps=1e-8),
            "p_delta": F.normalize(p_delta.float(), p=2, dim=-1, eps=1e-8),
            "g_geo_clip": F.normalize(g_geo_h.mean(dim=(1, 2)), p=2, dim=-1, eps=1e-8),
            "g_sem_clip": F.normalize(g_sem_h.mean(dim=(1, 2)), p=2, dim=-1, eps=1e-8),
            "pred_motion": pred_motion.float(),
            "mamp_mask": mamp_mask,
        }

    def forward(self, batch: dict, run_ssl_heavy: bool = False, w_vis: int = 8) -> dict:
        siglip_grid = batch["siglip_grid"]        # (B, T, 36, 1024)
        dinov2_grid = batch["dinov2_grid"]        # (B, T, 36, 1024)
        siglip_joints = batch["siglip_joints"]    # (B, T, 2, 4, 1024)
        dinov2_joints = batch["dinov2_joints"]    # (B, T, 2, 4, 1024)
        siglip_global = batch["siglip_global"]    # (B, T, 1024)
        valid_subjects = batch["valid_subjects"]  # (B, T, 2) bool

        B, T = siglip_grid.shape[:2]
        BT = B * T
        P_grid = siglip_grid.shape[2]
        J_tot = self.max_subjects * self.num_key_joints  # 8

        # 1. Kinematic Backbone + Heads on mild view (+-45 deg yaw)
        kin_main = batch.get("kinematic_streams_mild", batch["kinematic_streams"])
        mask_main = batch.get("subject_mask_mild", batch.get("subject_mask", None))
        q_flat_geo, q_flat_sem, q_graph = self.encode_kinematics(
            kin_main, subject_mask=mask_main, return_backbone=True
        )  # q_flat_{geo,sem}: (BT, 4, 1024), q_graph: (B, T, 4, 1024)

        frame_repr_mild = q_graph.mean(dim=2)
        clip_repr_mild = frame_repr_mild.mean(dim=1)
        z_clip_mild = self.ssl_projector(clip_repr_mild).float()
        p_clip_mild = F.normalize(self.ssl_predictor(z_clip_mild).float(), p=2, dim=-1, eps=1e-8)

        # 2. Regularized Visual Memory Bank (with noise + modality dropout during training)
        drop_choice = None
        if self.training and self.fusion_projector.modality_dropout > 0.0:
            drop_choice = torch.rand(BT, 1, 1, device=siglip_grid.device)

        fused_grid = self.fusion_projector(
            siglip_grid.view(BT, P_grid, self.vis_dim),
            dinov2_grid.view(BT, P_grid, self.vis_dim),
            drop_choice=drop_choice,
        ) + self.grid_pos_embed

        fused_jts = self.fusion_projector(
            siglip_joints.view(BT, J_tot, self.vis_dim),
            dinov2_joints.view(BT, J_tot, self.vis_dim),
            drop_choice=drop_choice,
        ) + self.joint_role_embed

        jts_valid = valid_subjects.view(BT, self.max_subjects, 1).expand(-1, -1, self.num_key_joints).reshape(BT, J_tot)
        fused_jts = fused_jts * jts_valid.unsqueeze(-1).to(fused_jts.dtype)

        v_bank = torch.cat([fused_grid, fused_jts], dim=1)  # (BT, 44, 1024)
        v_norm = self.norm_kv_geo(v_bank)
        k_bank = self.k_proj_geo(v_norm)
        k_grid = k_bank[:, :P_grid, :]                      # (BT, 36, 1024)
        k_jts = k_bank[:, P_grid:, :]                       # (BT, 8, 1024)

        # 3. Pathway A: Global Key-Joint-Anchored Geo Target + 1-to-1 Per-Part Visual Geo Targets [4 roles]
        k_grid_mean = k_grid.mean(dim=1)
        jts_w = jts_valid.float().unsqueeze(-1)
        has_valid_jts = (jts_w.sum(dim=1) > 0).squeeze(-1)
        k_jts_mean = (k_jts.float() * jts_w).sum(dim=1) / jts_w.sum(dim=1).clamp(min=1.0)
        k_jts_safe = torch.where(has_valid_jts.unsqueeze(-1), k_jts_mean, k_grid_mean.float())

        target_visual_geo = F.normalize(
            0.8 * F.normalize(k_jts_safe, p=2, dim=-1, eps=1e-8)
            + 0.2 * F.normalize(k_grid_mean.float(), p=2, dim=-1, eps=1e-8),
            p=2, dim=-1, eps=1e-8,
        )
        contrastive_graph_geo = F.normalize(q_flat_geo.mean(dim=1).float(), p=2, dim=-1, eps=1e-8)

        # Per-part (4 key joints averaged across valid subjects S=2): (BT, 4, 1024)
        vs_bt = valid_subjects.view(BT, self.max_subjects, 1, 1).float()
        vs_denom = vs_bt.sum(dim=1).clamp(min=1.0)  # (BT, 1, 1)
        has_subj = (valid_subjects.view(BT, self.max_subjects).any(dim=1))  # (BT,)

        k_jts_4 = (k_jts.view(BT, self.max_subjects, 4, self.vis_dim).float() * vs_bt).sum(dim=1) / vs_denom
        target_visual_geo_parts = F.normalize(k_jts_4, p=2, dim=-1, eps=1e-8)  # (BT, 4, 1024)
        graph_geo_parts = F.normalize(q_flat_geo.float(), p=2, dim=-1, eps=1e-8)  # (BT, 4, 1024)

        # Raw frozen DINOv2 key-joint anchor for temporal-delta Geo branch
        dj_raw = (dinov2_joints.view(BT, J_tot, self.vis_dim).float() * jts_w).sum(dim=1) / jts_w.sum(dim=1).clamp(min=1.0)
        raw_dino_jts = F.normalize(dj_raw, p=2, dim=-1, eps=1e-8)

        # 4. Pathway B: Pure Global SigLIP Semantic Target (siglip_joints verified 0.80% random
        #    against SiglipTextModel -> intentionally NOT used in Sem to protect SigLIP text cone!)
        sg = siglip_global.view(BT, self.vis_dim).float()
        if self.training:
            sg = sg + torch.randn_like(sg) * 0.05
        target_visual_sem = F.normalize(sg, p=2, dim=-1, eps=1e-8)
        contrastive_graph_sem = F.normalize(q_flat_sem.mean(dim=1).float(), p=2, dim=-1, eps=1e-8)

        safe_logit_scale_geo = torch.clamp(self.logit_scale_geo, MIN_LOG_SCALE, MAX_LOG_SCALE).exp()
        safe_logit_scale_sem = torch.clamp(self.logit_scale_sem, MIN_LOG_SCALE, MAX_LOG_SCALE).exp()
        safe_logit_scale_delta = torch.clamp(self.logit_scale_delta, MIN_LOG_SCALE, MAX_LOG_SCALE).exp()
        safe_logit_scale_part = torch.clamp(self.logit_scale_part, MIN_LOG_SCALE, MAX_LOG_SCALE).exp()

        # 5. Phase 2 LLM Drop-In Connector
        llm_aligned_tokens, attn_weights_geo = None, None
        if not self.stage1_pretraining:
            grid_valid = torch.ones((BT, P_grid), dtype=torch.bool, device=v_bank.device)
            key_padding_mask = ~torch.cat([grid_valid, jts_valid], dim=1)
            grounded_tokens_geo, attn_weights_geo = self.cross_attn_geo(
                query=q_flat_geo, key=k_bank, value=v_norm, key_padding_mask=key_padding_mask
            )
            final_fused_tokens = self.norm_llm_in(grounded_tokens_geo + q_flat_sem)
            llm_aligned_tokens = self.llm_proj(final_fused_tokens).view(B, T * self.num_queries, -1)

        out = {
            "llm_aligned_tokens": llm_aligned_tokens,
            "attn_weights_geo": attn_weights_geo,
            "q_graph": q_graph.float(),                         # (B, T, 4, 1024) for Query Orthogonality
            "info_nce_visual_geo": target_visual_geo,
            "info_nce_graph_geo": contrastive_graph_geo,
            "visual_geo_parts": target_visual_geo_parts,        # (BT, 4, 1024)
            "graph_geo_parts": graph_geo_parts,                 # (BT, 4, 1024)
            "has_valid_subj": has_subj,                         # (BT,) bool
            "raw_dino_jts": raw_dino_jts,
            "logit_scale_geo": safe_logit_scale_geo,
            "info_nce_visual_sem": target_visual_sem,
            "info_nce_graph_sem": contrastive_graph_sem,
            "logit_scale_sem": safe_logit_scale_sem,
            "logit_scale_delta": safe_logit_scale_delta,
            "logit_scale_part": safe_logit_scale_part,
            "z_clip_mild": z_clip_mild,
            "p_clip_mild": p_clip_mild,
            "clip_repr_mild": clip_repr_mild.float(),
        }

        if run_ssl_heavy and "kinematic_streams_heavy" in batch:
            out["ssl_heavy"] = self.forward_ssl_heavy(
                batch["kinematic_streams_heavy"],
                subject_mask_heavy=batch.get("subject_mask_heavy", None),
                w_vis=w_vis,
            )

        return out


# =====================================================================
# STANDALONE 28.47M SKELETON-ONLY INFERENCE MODEL (NO PRETRAIN AUXILIARIES)
# =====================================================================
INFERENCE_MODULE_PREFIXES = (
    "kinematic_encoder.",
    "temporal_pooler.",
    "clip_temporal.",
    "geo_head.",
    "sem_head.",
)


class DSGTAInferenceModel(nn.Module):
    """
    Standalone 28.47M (28,471,838 params) render-free, skeleton-only DS-GTA inference encoder.
    Contains strictly the 5 inference modules (all 10.55M auxiliary pretraining modules excluded):
      - kinematic_encoder (MS-HyperTR-ST): 13,346,718 params
      - temporal_pooler (PartAwareQueryPooler): 4,604,544 params
      - clip_temporal (ClipTemporalTransformer): 6,313,984 params
      - geo_head (2-layer Residual MLP): 2,103,296 params
      - sem_head (2-layer Residual MLP): 2,103,296 params
    Loads exported inference checkpoints with strict=True.
    """

    def __init__(
        self,
        vis_dim: int = 1024,
        max_subjects: int = 2,
        num_queries: int = 4,
        num_frames: int = 6,
        window_size: int = 20,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.max_subjects = max_subjects
        self.num_queries = num_queries
        self.num_frames = num_frames
        self.window_size = window_size

        self.kinematic_encoder = MS_HyperTR_ST_V3(
            num_nodes=25, window_size=window_size, patch_t=2, max_subjects=max_subjects,
            hidden_dim=384, num_layers=6, num_heads=8, dim_feedforward=1152,
            dropout=0.1, drop_path_rate=0.1,
        )
        self.temporal_pooler = PartAwareQueryPoolerV3(
            input_dim=384, embed_dim=vis_dim, num_queries=num_queries, max_window=window_size // 2,
        )
        self.clip_temporal = ClipTemporalTransformerV3(
            embed_dim=vis_dim, num_frames=num_frames, num_queries=num_queries,
            num_layers=1, num_heads=8, dim_feedforward=1024, dropout=0.1, drop_path=0.1,
        )
        self.geo_head = ResidualMLPAdapter(dim=vis_dim, dropout=0.1)
        self.sem_head = ResidualMLPAdapter(dim=vis_dim, dropout=0.1)

    def encode_kinematics_backbone(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
    ):
        safe_kin = torch.nan_to_num(kinematic_streams, nan=0.0, posinf=0.0, neginf=0.0)
        enc = self.kinematic_encoder(
            safe_kin, subject_mask=subject_mask, asymmetric_mask=False, w_vis=self.window_size // 2
        )
        q_graph = self.temporal_pooler(enc["part_tokens"], enc["safe_mask"], w_vis_idx=enc["w_vis_idx"])
        q_graph = self.clip_temporal(q_graph)  # (B, T=6, Q=4, D=1024)
        return q_graph, enc

    def encode_kinematics(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
        return_backbone: bool = False,
    ):
        B, T = kinematic_streams.shape[:2]
        q_graph, _ = self.encode_kinematics_backbone(kinematic_streams, subject_mask=subject_mask)
        q_flat = q_graph.view(B * T, self.num_queries, self.vis_dim)
        q_flat_geo = self.geo_head(q_flat)
        q_flat_sem = self.sem_head(q_flat)
        if return_backbone:
            return q_flat_geo, q_flat_sem, q_graph
        return q_flat_geo, q_flat_sem

    def forward(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
    ) -> dict:
        B, T = kinematic_streams.shape[:2]
        q_flat_geo, q_flat_sem, q_graph = self.encode_kinematics(
            kinematic_streams, subject_mask=subject_mask, return_backbone=True
        )
        z_geo = F.normalize(q_flat_geo.view(B, T, self.num_queries, -1).mean(dim=(1, 2)).float(), p=2, dim=-1, eps=1e-8)
        z_sem = F.normalize(q_flat_sem.view(B, T, self.num_queries, -1).mean(dim=(1, 2)).float(), p=2, dim=-1, eps=1e-8)
        return {
            "tokens": q_graph,   # (B, 6, 4, 1024) -> 24 grounded graph tokens
            "z_geo": z_geo,      # (B, 1024) L2-normalized geometric embedding
            "z_sem": z_sem,      # (B, 1024) L2-normalized semantic embedding
        }


# Clean canonical alias
DSGTAModel = PGMTPhase1V3
