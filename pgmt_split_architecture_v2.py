import math
import copy
import logging
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Tight temperature cap (max scale = 20.0, tau >= 0.05) to prevent softmax saturation & memorization
MAX_LOG_SCALE = math.log(20.0)
MIN_LOG_SCALE = 0.0


def get_nan_hook(name: str):
    """Detects exact leaf module causing NaN/Inf explosions during forward pass."""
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
    Ensures valid (B, T, W, S) boolean subject mask where every (b, t) frame has at least
    one unmasked subject (Subject 0 fallback on the rare ~0.5% completely empty frames)
    so attention softmax never receives an all-masked row.
    """
    if subject_mask is None:
        mask = (joints.abs().sum(dim=(-1, -2)) > 1e-6)  # (B, T, W, S)
    else:
        mask = subject_mask.bool().clone()

    # If any (b, t) has zero valid tokens across all (W, S), unmask Subject 0 for that frame
    has_any = mask.any(dim=(-1, -2))  # (B, T)
    if not has_any.all():
        mask = mask.clone()
        mask[~has_any, :, 0] = True
    return mask


# =====================================================================
# MODULE 1: REGULARIZED DUAL-STREAM VISUAL FUSION PROJECTOR
# =====================================================================
class DualStreamFusionProjector(nn.Module):
    """
    Fuses raw SigLIP (semantic) and raw DINOv2 (geometric) tokens with:
    - Independent LayerNorm per backbone.
    - Modality dropout during training (randomly zeros SigLIP or DINOv2 per frame, never both)
      to prevent DINOv2 static-pose shortcut collapse.
    - Internal MLP dropout for visual-side regularization.
    """
    def __init__(
        self,
        siglip_dim: int = 1024,
        dinov2_dim: int = 1024,
        output_dim: int = 1024,
        dropout: float = 0.2,
        modality_dropout: float = 0.25,
    ):
        super().__init__()
        self.modality_dropout = float(modality_dropout)
        self.norm_siglip = nn.LayerNorm(siglip_dim)
        self.norm_dinov2 = nn.LayerNorm(dinov2_dim)
        self.mlp = nn.Sequential(
            nn.Linear(siglip_dim + dinov2_dim, 2048),
            nn.GELU(),
            nn.LayerNorm(2048),
            nn.Dropout(dropout),
            nn.Linear(2048, output_dim),
        )

    def forward(
        self,
        siglip_feat: torch.Tensor,
        dinov2_feat: torch.Tensor,
        drop_choice: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        s = self.norm_siglip(siglip_feat)
        d = self.norm_dinov2(dinov2_feat)

        if self.training and self.modality_dropout > 0.0:
            if drop_choice is None:
                drop_choice = torch.rand(s.shape[0], 1, 1, device=s.device)
            drop_s = drop_choice < (0.5 * self.modality_dropout)
            drop_d = (drop_choice >= (0.5 * self.modality_dropout)) & (drop_choice < self.modality_dropout)
            s = s.masked_fill(drop_s, 0.0)
            d = d.masked_fill(drop_d, 0.0)

        return self.mlp(torch.cat([s, d], dim=-1))


# =====================================================================
# AUTOCAST-SAFE PRE-NORM TRANSFORMER BLOCK (SDPA / FLASHATTENTION)
# =====================================================================
class PreNormTransformerBlock(nn.Module):
    """
    Explicit Pre-Norm Transformer block using nn.MultiheadAttention (SDPA / FlashAttention).
    Avoids PyTorch's eval-mode C++ `_transformer_encoder_layer_fwd` fast-path bug where
    mixed BFloat16 inputs and Float32 weights raise a dtype mismatch under autocast.
    """
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, dropout: float = 0.1):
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

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


# =====================================================================
# MODULE 2: MULTI-STREAM HYPERGRAPH TRANSFORMER (MS-HyperTR V2 - PATH 3)
# =====================================================================
class MS_HyperTR_V2(nn.Module):
    """
    Processes Joints, Bones, and Motion streams simultaneously with:
    - Independent per-stream LayerNorm before fusion (fixes 13.7 : 4.2 : 1.0 stream scale crush).
    - Strict key_padding_mask for absent Subject 2 tokens.
    - Optional MAMP-style random spatiotemporal masking (`mask_ratio > 0`) using a learnable
      `mask_token` for 3D velocity reconstruction.
    """
    def __init__(
        self,
        num_nodes: int = 25,
        window_size: int = 16,
        max_subjects: int = 2,
        in_dim: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.joint_embed = nn.Linear(in_dim, hidden_dim)
        self.bone_embed = nn.Linear(in_dim, hidden_dim)
        self.motion_embed = nn.Linear(in_dim, hidden_dim)

        # Per-stream LayerNorm equalizes Joints, Bones, and Motion variance before summation
        self.norm_joint = nn.LayerNorm(hidden_dim)
        self.norm_bone = nn.LayerNorm(hidden_dim)
        self.norm_motion = nn.LayerNorm(hidden_dim)

        scale = 1.0 / math.sqrt(hidden_dim)
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, 1, 1, num_nodes, hidden_dim) * scale)
        self.temporal_pos = nn.Parameter(torch.randn(1, 1, window_size, 1, 1, hidden_dim) * scale)
        self.subject_pos = nn.Parameter(torch.randn(1, 1, 1, max_subjects, 1, hidden_dim) * scale)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 1, 1, 1, hidden_dim) * scale)

        self.layers = nn.ModuleList([
            PreNormTransformerBlock(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(
        self,
        physics_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.0,
        return_tokens: bool = False,
    ):
        # physics_streams: (B, T, 3, W, S, V, 3)
        B, T, _, W, S, V, _ = physics_streams.shape
        joints = physics_streams[:, :, 0]
        bones = physics_streams[:, :, 1]
        motion = physics_streams[:, :, 2]

        safe_mask = _ensure_safe_subject_mask(joints, subject_mask)  # (B, T, W, S) bool

        fused = (
            self.norm_joint(self.joint_embed(joints))
            + self.norm_bone(self.bone_embed(bones))
            + self.norm_motion(self.motion_embed(motion))
        )

        # Optional MAMP-style random masking on valid subject tokens BEFORE adding positional embeddings
        mamp_mask = None
        if mask_ratio > 0.0:
            valid_toks = safe_mask.unsqueeze(-1).expand(B, T, W, S, V)
            rand_mask = (torch.rand(B, T, W, S, V, device=fused.device) < mask_ratio) & valid_toks
            # Guarantee at least one valid token stays unmasked per (b, t)
            all_masked = (rand_mask == valid_toks).all(dim=(2, 3, 4))  # (B, T)
            if all_masked.any():
                rand_mask[all_masked, 0, 0, 0] = False
            mamp_mask = rand_mask
            mask_tok = self.mask_token.to(fused.dtype).expand_as(fused)
            fused = torch.where(mamp_mask.unsqueeze(-1), mask_tok, fused)

        fused = (
            fused
            + self.spatial_pos[:, :, :, :, :V, :]
            + self.temporal_pos[:, :, :W, :, :, :]
            + self.subject_pos[:, :, :, :S, :, :]
        )

        # Zero absent subject tokens before Transformer and pass key_padding_mask (True = ignore)
        token_valid = safe_mask.unsqueeze(-1).expand(B, T, W, S, V)
        fused = fused * token_valid.unsqueeze(-1).to(fused.dtype)
        key_padding_mask = ~token_valid.reshape(B * T, W * S * V)

        out_seq = fused.view(B * T, W * S * V, -1)
        for blk in self.layers:
            out_seq = blk(out_seq, key_padding_mask=key_padding_mask)
        out_tokens = out_seq.view(B, T, W, S, V, -1)

        # Strictly zero absent subjects in output before pooling over V
        out_tokens = out_tokens * token_valid.unsqueeze(-1).to(out_tokens.dtype)
        pooled_v = out_tokens.mean(dim=4)                          # (B, T, W, S, D)
        pooled_sw = pooled_v.permute(0, 1, 3, 2, 4).contiguous()   # (B, T, S, W, D)

        if return_tokens:
            return pooled_sw, out_tokens, mamp_mask, safe_mask
        return pooled_sw, safe_mask


# =====================================================================
# MODULE 3: MASKED TEMPORAL QUERY POOLER + CROSS-FRAME CLIP TRANSFORMER
# =====================================================================
class TemporalQueryPoolerV2(nn.Module):
    def __init__(self, input_dim: int = 256, embed_dim: int = 1024, num_queries: int = 4):
        super().__init__()
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, embed_dim) / math.sqrt(embed_dim))
        self.kv_proj = nn.Linear(input_dim, embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        ms_hypertr_features: torch.Tensor,
        safe_subject_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # ms_hypertr_features: (B, T, S, W, D)
        B, T, S, W, D = ms_hypertr_features.shape
        kv = self.kv_proj(ms_hypertr_features.view(B * T, S * W, D))
        queries = self.query_tokens.expand(B * T, -1, -1)

        key_padding_mask = None
        if safe_subject_mask is not None:
            # safe_subject_mask: (B, T, W, S) -> (B, T, S, W) -> (B*T, S*W)
            mask_sw = safe_subject_mask.permute(0, 1, 3, 2).contiguous()
            key_padding_mask = ~mask_sw.view(B * T, S * W)

        pooled_out, _ = self.cross_attn(queries, kv, kv, key_padding_mask=key_padding_mask)
        return self.norm(pooled_out).view(B, T, self.num_queries, -1)


class ClipTemporalTransformer(nn.Module):
    """
    Lightweight 2-layer Pre-Norm Transformer across the T=6 frame-level query groups (B, T*Q, D).
    Gives every frame token full clip-level directional awareness (t_0 -> t_5) so the backbone
    can distinguish reversed actions (e.g., sit down vs. stand up) while preserving exact
    (B, T, Q, D) frame-grounded token layout for downstream LLM cross-attention.
    """
    def __init__(
        self,
        embed_dim: int = 1024,
        num_frames: int = 6,
        num_queries: int = 4,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.num_queries = num_queries
        self.frame_pos_embed = nn.Parameter(
            torch.randn(1, num_frames, 1, embed_dim) / math.sqrt(embed_dim)
        )
        self.layers = nn.ModuleList([
            PreNormTransformerBlock(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 2,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, q_graph: torch.Tensor) -> torch.Tensor:
        # q_graph: (B, T, Q, D)
        B, T, Q, D = q_graph.shape
        out = (q_graph + self.frame_pos_embed[:, :T, :, :]).reshape(B, T * Q, D)
        for blk in self.layers:
            out = blk(out)
        out = self.norm(q_graph.reshape(B, T * Q, D) + out)
        return out.view(B, T, Q, D)


class MaskedDirectCrossAttention(nn.Module):
    """
    Scaled dot-product cross-attention supporting key_padding_mask (True = masked/absent token)
    so absent subjects' zeroed key-joint tokens never pollute downstream LLM grounding.
    """
    def __init__(self, embed_dim: int):
        super().__init__()
        self.scale = 1.0 / math.sqrt(embed_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ):
        attn_scores = torch.bmm(query.float(), key.float().transpose(1, 2)) * self.scale
        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(key_padding_mask.unsqueeze(1), -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1).to(value.dtype)
        out = torch.bmm(attn_weights, value)
        return out, attn_weights


# =====================================================================
# MODULE 4: EMA KINEMATIC TEACHER (FOR DUAL-VIEW SELF-DISTILLATION)
# =====================================================================
class KinematicEMATeacher(nn.Module):
    """
    Momentum-updated (stop-grad) teacher mirror of the kinematic backbone + ssl_projector.
    Kept outside DDP so no gradient reduction overhead is incurred.
    """
    def __init__(self, student_model: "PGMTPhase1V2"):
        super().__init__()
        self.kinematic_encoder = copy.deepcopy(student_model.kinematic_encoder)
        self.temporal_pooler = copy.deepcopy(student_model.temporal_pooler)
        self.clip_temporal = copy.deepcopy(student_model.clip_temporal)
        self.ssl_projector = copy.deepcopy(student_model.ssl_projector)

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def update(self, student_model: "PGMTPhase1V2", momentum: float = 0.996):
        pairs = [
            (self.kinematic_encoder, student_model.kinematic_encoder),
            (self.temporal_pooler, student_model.temporal_pooler),
            (self.clip_temporal, student_model.clip_temporal),
            (self.ssl_projector, student_model.ssl_projector),
        ]
        for t_mod, s_mod in pairs:
            for tp, sp in zip(t_mod.parameters(), s_mod.parameters()):
                tp.data.mul_(momentum).add_(sp.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def forward(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          z_clip:  (B, ssl_dim) normalized clip-level EMA target
          z_frame: (B, T, ssl_dim) normalized frame-level EMA target
        """
        safe_kin = torch.nan_to_num(kinematic_streams, nan=0.0, posinf=0.0, neginf=0.0)
        ms_feat, safe_mask = self.kinematic_encoder(safe_kin, subject_mask=subject_mask, mask_ratio=0.0)
        ms_feat = torch.nan_to_num(ms_feat, nan=0.0, posinf=0.0, neginf=0.0)
        q_graph = self.temporal_pooler(ms_feat, safe_subject_mask=safe_mask)   # (B, T, Q, D)
        q_graph = self.clip_temporal(q_graph)                                  # (B, T, Q, D)

        frame_repr = q_graph.mean(dim=2)                                       # (B, T, D)
        clip_repr = frame_repr.mean(dim=1)                                     # (B, D)

        z_clip = F.normalize(self.ssl_projector(clip_repr).float(), p=2, dim=-1, eps=1e-8)
        z_frame = F.normalize(self.ssl_projector(frame_repr).float(), p=2, dim=-1, eps=1e-8)
        return z_clip, z_frame


# =====================================================================
# MODULE 5: MASTER PHASE 1 V2 ARCHITECTURE (PATH 3 HYBRID)
# =====================================================================
class PGMTPhase1V2(nn.Module):
    """
    PGMT Phase 1 v2 (Path 3) Hybrid Architecture:
    - Kinematic Backbone: MS_HyperTR_V2 (per-stream LayerNorm + Subject-2 mask + W=16)
      -> TemporalQueryPoolerV2 (Subject-2 masked) -> ClipTemporalTransformer (cross-frame T=6).
    - Pure 3D Kinematic SSL (Phase 1 pretraining):
        * Dual-View EMA Self-Distillation (ssl_projector + ssl_predictor, BYOL + VICReg)
        * MAMP-style Masked 3D Motion Velocity Prediction (mamp_motion_head)
    - De-Confounded Visual-Language Grounding (existing 118 GB S2-Balanced+ shards):
        * Pathway A (Geometric Grounding): Regularized DualStreamFusionProjector (with modality dropout)
          + key-joint-anchored target (0.8 * key_joints + 0.2 * grid) + capped logit_scale <= 20.
        * Pathway B (Semantic Anchor): Pure person-cropped SigLIP alignment + Temporal-Delta dynamics.
    - Downstream LLM Mode (stage1_pretraining=False): identical (B, T*4, llm_dim) output interface
      cross-attending over the full 44-token visual memory bank.
    """
    def __init__(
        self,
        vis_dim: int = 1024,
        grid_tokens: int = 36,
        num_key_joints: int = 4,
        max_subjects: int = 2,
        num_queries: int = 4,
        num_frames: int = 6,
        window_size: int = 16,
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

        # 1. Regularized Dual-Vision Fusion (with modality dropout to stop DINOv2-only shortcut)
        self.fusion_projector = DualStreamFusionProjector(
            siglip_dim=vis_dim,
            dinov2_dim=vis_dim,
            output_dim=vis_dim,
            dropout=0.2,
            modality_dropout=0.25,
        )

        pos_scale = 1.0 / math.sqrt(vis_dim)
        self.grid_pos_embed = nn.Parameter(torch.randn(1, grid_tokens, vis_dim) * pos_scale)
        self.joint_role_embed = nn.Parameter(
            torch.randn(1, max_subjects * num_key_joints, vis_dim) * pos_scale
        )

        # 2. Upgraded Kinematic Backbone + Masked Pooler + Cross-Frame Clip Temporal Transformer
        self.kinematic_encoder = MS_HyperTR_V2(
            hidden_dim=256,
            window_size=window_size,
            max_subjects=max_subjects,
        )
        self.temporal_pooler = TemporalQueryPoolerV2(
            input_dim=256,
            embed_dim=vis_dim,
            num_queries=num_queries,
        )
        self.clip_temporal = ClipTemporalTransformer(
            embed_dim=vis_dim,
            num_frames=num_frames,
            num_queries=num_queries,
            num_layers=2,
            num_heads=8,
            dropout=0.1,
        )

        # 3. Phase 1 Skeleton-SSL Heads (BYOL + VICReg + MAMP Motion Velocity Decoder)
        self.ssl_projector = nn.Sequential(
            nn.Linear(vis_dim, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
            nn.Linear(2048, ssl_dim),
        )
        self.ssl_predictor = nn.Sequential(
            nn.Linear(ssl_dim, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Linear(1024, ssl_dim),
        )
        self.mamp_motion_head = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 3),
        )

        # 4. Pathway A: De-Shortcutted Geometric Grounding & Downstream Cross-Attention
        self.q_proj_geo = nn.Linear(vis_dim, vis_dim)
        self.k_proj_geo = nn.Linear(vis_dim, vis_dim)
        self.norm_q_geo = nn.LayerNorm(vis_dim)
        self.norm_kv_geo = nn.LayerNorm(vis_dim)
        self.cross_attn_geo = MaskedDirectCrossAttention(embed_dim=vis_dim)
        self.logit_scale_geo = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

        # 5. Pathway B: Pure Semantic SigLIP Anchor + Temporal-Delta Dynamics Scale
        self.q_proj_sem = nn.Linear(vis_dim, vis_dim)
        self.norm_q_sem = nn.LayerNorm(vis_dim)
        self.logit_scale_sem = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))
        self.logit_scale_delta = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

        # 6. Downstream LLM Multimodal Connector (preserved exact interface)
        if not self.stage1_pretraining:
            self.norm_llm_in = nn.LayerNorm(vis_dim)
            self.llm_proj = nn.Sequential(
                nn.Linear(vis_dim, llm_dim),
                nn.GELU(),
                nn.Linear(llm_dim, llm_dim),
            )

    def register_nan_hooks(self):
        for name, module in self.named_modules():
            if len(list(module.children())) == 0:
                module.register_forward_hook(get_nan_hook(name))
        logger.info("[*] Diagnostic NaN/Inf sniffer attached to all leaf modules.")

    def encode_kinematics_backbone(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.0,
        return_tokens: bool = False,
    ):
        """
        Runs the shared kinematic backbone:
        MS_HyperTR_V2 -> TemporalQueryPoolerV2 -> ClipTemporalTransformer.
        Returns q_graph of shape (B, T, Q, vis_dim) (plus MAMP tokens if return_tokens=True).
        """
        safe_kin = torch.nan_to_num(kinematic_streams, nan=0.0, posinf=0.0, neginf=0.0)
        if return_tokens:
            ms_features, out_tokens, mamp_mask, safe_mask = self.kinematic_encoder(
                safe_kin, subject_mask=subject_mask, mask_ratio=mask_ratio, return_tokens=True
            )
        else:
            ms_features, safe_mask = self.kinematic_encoder(
                safe_kin, subject_mask=subject_mask, mask_ratio=mask_ratio, return_tokens=False
            )
            out_tokens, mamp_mask = None, None

        ms_features = torch.nan_to_num(ms_features, nan=0.0, posinf=0.0, neginf=0.0)
        q_graph = self.temporal_pooler(ms_features, safe_subject_mask=safe_mask)  # (B, T, Q, D)
        q_graph = self.clip_temporal(q_graph)                                     # (B, T, Q, D)
        if return_tokens:
            return q_graph, out_tokens, mamp_mask, safe_mask
        return q_graph

    def encode_kinematics(
        self,
        kinematic_streams: torch.Tensor,
        subject_mask: Optional[torch.Tensor] = None,
        return_backbone: bool = False,
    ):
        """
        Pure-skeleton forward pass (used in inductive k-NN, Linear Probe, and Zero-Shot eval
        without touching any visual features).
        Returns:
          q_flat_geo: (B*T, num_queries, D)
          q_flat_sem: (B*T, num_queries, D)
          (optionally q_graph: (B, T, num_queries, D) if return_backbone=True)
        """
        B, T = kinematic_streams.shape[:2]
        q_graph = self.encode_kinematics_backbone(kinematic_streams, subject_mask=subject_mask, mask_ratio=0.0)
        q_flat = q_graph.view(B * T, self.num_queries, self.vis_dim)
        q_flat_geo = self.norm_q_geo(self.q_proj_geo(q_flat))
        q_flat_sem = self.norm_q_sem(self.q_proj_sem(q_flat))
        if return_backbone:
            return q_flat_geo, q_flat_sem, q_graph
        return q_flat_geo, q_flat_sem

    def forward_ssl_heavy(
        self,
        kinematic_streams_heavy: torch.Tensor,
        subject_mask_heavy: Optional[torch.Tensor] = None,
        mask_ratio: float = 0.5,
    ) -> dict:
        """
        Forward pass on heavily augmented + randomly masked 3D skeleton view:
        - Returns BYOL projected/predicted clip & frame representations for EMA self-distillation + VICReg.
        - Returns MAMP predicted 3D velocity at masked joint-frame tokens.
        """
        q_graph, out_tokens, mamp_mask, safe_mask = self.encode_kinematics_backbone(
            kinematic_streams_heavy,
            subject_mask=subject_mask_heavy,
            mask_ratio=mask_ratio,
            return_tokens=True,
        )
        frame_repr = q_graph.mean(dim=2)                                # (B, T, D)
        clip_repr = frame_repr.mean(dim=1)                              # (B, D)

        z_clip = self.ssl_projector(clip_repr)                          # (B, ssl_dim)
        p_clip = self.ssl_predictor(z_clip)                             # (B, ssl_dim)
        z_frame = self.ssl_projector(frame_repr)                        # (B, T, ssl_dim)
        p_frame = self.ssl_predictor(z_frame)                           # (B, T, ssl_dim)

        pred_motion = self.mamp_motion_head(out_tokens)                 # (B, T, W, S, V, 3)

        return {
            "z_clip": z_clip.float(),
            "p_clip": F.normalize(p_clip.float(), p=2, dim=-1, eps=1e-8),
            "z_frame": z_frame.float(),
            "p_frame": F.normalize(p_frame.float(), p=2, dim=-1, eps=1e-8),
            "pred_motion": pred_motion.float(),
            "mamp_mask": mamp_mask,
            "safe_mask": safe_mask,
        }

    def forward(self, batch: dict, run_ssl_heavy: bool = False, mamp_mask_ratio: float = 0.5) -> dict:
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

        # 1. Kinematic Graph Queries on mild/clean view (for cross-modal grounding + mild SSL)
        kin_main = batch.get("kinematic_streams_mild", batch["kinematic_streams"])
        mask_main = batch.get("subject_mask_mild", batch.get("subject_mask", None))
        q_flat_geo, q_flat_sem, q_graph = self.encode_kinematics(
            kin_main, subject_mask=mask_main, return_backbone=True
        )

        # Mild-view SSL projection/prediction (for symmetric BYOL + VICReg)
        frame_repr_mild = q_graph.mean(dim=2)          # (B, T, D)
        clip_repr_mild = frame_repr_mild.mean(dim=1)   # (B, D)
        z_clip_mild = self.ssl_projector(clip_repr_mild).float()
        p_clip_mild = F.normalize(self.ssl_predictor(z_clip_mild).float(), p=2, dim=-1, eps=1e-8)

        # 2. Regularized Dual-Vision Fusion (shared modality dropout mask across grid & joints per frame)
        drop_choice = None
        if self.training and self.fusion_projector.modality_dropout > 0.0:
            drop_choice = torch.rand(BT, 1, 1, device=siglip_grid.device)

        s_grid_flat = siglip_grid.view(BT, P_grid, self.vis_dim)
        d_grid_flat = dinov2_grid.view(BT, P_grid, self.vis_dim)
        fused_grid = self.fusion_projector(s_grid_flat, d_grid_flat, drop_choice=drop_choice) + self.grid_pos_embed

        s_jts_flat = siglip_joints.view(BT, J_tot, self.vis_dim)
        d_jts_flat = dinov2_joints.view(BT, J_tot, self.vis_dim)
        fused_jts = self.fusion_projector(s_jts_flat, d_jts_flat, drop_choice=drop_choice) + self.joint_role_embed

        jts_valid = valid_subjects.view(BT, self.max_subjects, 1).expand(-1, -1, self.num_key_joints).reshape(BT, J_tot)
        fused_jts = fused_jts * jts_valid.unsqueeze(-1).to(fused_jts.dtype)

        # Unified 44-token visual memory bank for downstream LLM cross-attention
        v_bank = torch.cat([fused_grid, fused_jts], dim=1)  # (BT, 44, D)
        v_norm = self.norm_kv_geo(v_bank)
        k_bank = self.k_proj_geo(v_norm)                    # (BT, 44, D)

        k_grid = k_bank[:, :P_grid, :]                      # (BT, 36, D)
        k_jts = k_bank[:, P_grid:, :]                       # (BT, 8, D)

        # 3. Pathway A Target: Key-joint-anchored (0.8 * key_joints + 0.2 * grid) to cut 0.91 setup bias of grid
        k_grid_mean = k_grid.mean(dim=1)
        jts_weight = jts_valid.float().unsqueeze(-1)
        jts_denom = jts_weight.sum(dim=1)
        has_valid_jts = (jts_denom > 0).squeeze(-1)
        k_jts_mean = (k_jts.float() * jts_weight).sum(dim=1) / jts_denom.clamp(min=1.0)
        k_jts_safe = torch.where(has_valid_jts.unsqueeze(-1), k_jts_mean, k_grid_mean.float())

        target_visual_geo = (
            0.8 * F.normalize(k_jts_safe, p=2, dim=-1, eps=1e-8)
            + 0.2 * F.normalize(k_grid_mean.float(), p=2, dim=-1, eps=1e-8)
        )
        target_visual_geo = F.normalize(target_visual_geo, p=2, dim=-1, eps=1e-8)
        contrastive_graph_geo = F.normalize(q_flat_geo.mean(dim=1).float(), p=2, dim=-1, eps=1e-8)

        # Raw frozen DINOv2 key-joint anchor (de-confounded temporal delta target for Geo branch)
        dj_valid = valid_subjects.view(BT, self.max_subjects, 1).expand(-1, -1, self.num_key_joints).reshape(BT, J_tot)
        dj_w = dj_valid.float().unsqueeze(-1)
        dj_raw = (dinov2_joints.view(BT, J_tot, self.vis_dim).float() * dj_w).sum(dim=1) / dj_w.sum(dim=1).clamp(min=1.0)
        raw_dino_jts = F.normalize(dj_raw, p=2, dim=-1, eps=1e-8)

        # 4. Pathway B Target: Pure Person-Cropped SigLIP Semantic Anchor
        target_visual_sem = F.normalize(siglip_global.view(BT, self.vis_dim).float(), p=2, dim=-1, eps=1e-8)
        contrastive_graph_sem = F.normalize(q_flat_sem.mean(dim=1).float(), p=2, dim=-1, eps=1e-8)

        # Tightly capped logit scales (max = 20.0)
        safe_logit_scale_geo = torch.clamp(self.logit_scale_geo, min=MIN_LOG_SCALE, max=MAX_LOG_SCALE).exp()
        safe_logit_scale_sem = torch.clamp(self.logit_scale_sem, min=MIN_LOG_SCALE, max=MAX_LOG_SCALE).exp()
        safe_logit_scale_delta = torch.clamp(self.logit_scale_delta, min=MIN_LOG_SCALE, max=MAX_LOG_SCALE).exp()

        # 5. Downstream LLM Cross-Attention Pathway (exact interface preserved)
        llm_aligned_tokens = None
        attn_weights_geo = None
        if not self.stage1_pretraining:
            grid_valid = torch.ones((BT, P_grid), dtype=torch.bool, device=v_bank.device)
            bank_valid = torch.cat([grid_valid, jts_valid], dim=1)  # (BT, 44)
            key_padding_mask = ~bank_valid

            grounded_tokens_geo, attn_weights_geo = self.cross_attn_geo(
                query=q_flat_geo,
                key=k_bank,
                value=v_norm,
                key_padding_mask=key_padding_mask,
            )
            final_fused_tokens = self.norm_llm_in(grounded_tokens_geo + q_flat_sem)
            llm_aligned_tokens = self.llm_proj(final_fused_tokens).view(B, T * self.num_queries, -1)

        out = {
            "llm_aligned_tokens": llm_aligned_tokens,
            "attn_weights_geo": attn_weights_geo,
            "info_nce_visual_geo": target_visual_geo,       # (B*T, D) fp32 normalized
            "info_nce_graph_geo": contrastive_graph_geo,    # (B*T, D) fp32 normalized
            "raw_dino_jts": raw_dino_jts,                   # (B*T, D) fp32 normalized (frozen)
            "logit_scale_geo": safe_logit_scale_geo,
            "info_nce_visual_sem": target_visual_sem,       # (B*T, D) fp32 normalized
            "info_nce_graph_sem": contrastive_graph_sem,    # (B*T, D) fp32 normalized
            "logit_scale_sem": safe_logit_scale_sem,
            "logit_scale_delta": safe_logit_scale_delta,
            "z_clip_mild": z_clip_mild,                     # (B, ssl_dim) fp32
            "p_clip_mild": p_clip_mild,                     # (B, ssl_dim) fp32 normalized
        }

        # 6. Optional Heavy-View SSL + MAMP Forward Pass (inside DDP forward so all params sync cleanly!)
        if run_ssl_heavy and "kinematic_streams_heavy" in batch:
            ssl_heavy = self.forward_ssl_heavy(
                batch["kinematic_streams_heavy"],
                subject_mask_heavy=batch.get("subject_mask_heavy", None),
                mask_ratio=mamp_mask_ratio,
            )
            out["ssl_heavy"] = ssl_heavy

        return out
