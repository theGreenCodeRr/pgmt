import math
import logging
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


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


# =====================================================================
# MODULE 1: TRAINABLE DUAL-STREAM VISUAL FUSION PROJECTOR
# =====================================================================
class DualStreamFusionProjector(nn.Module):
    """
    Replaces the accidentally-frozen random fusion_projector from v1.
    Applies independent LayerNorm to raw SigLIP (semantic) and raw DINOv2 (geometric)
    tokens so neither backbone dominates by scale, then fuses them via a trainable MLP.
    """
    def __init__(self, siglip_dim: int = 1024, dinov2_dim: int = 1024, output_dim: int = 1024):
        super().__init__()
        self.norm_siglip = nn.LayerNorm(siglip_dim)
        self.norm_dinov2 = nn.LayerNorm(dinov2_dim)
        self.mlp = nn.Sequential(
            nn.Linear(siglip_dim + dinov2_dim, 2048),
            nn.GELU(),
            nn.LayerNorm(2048),
            nn.Linear(2048, output_dim),
        )

    def forward(self, siglip_feat: torch.Tensor, dinov2_feat: torch.Tensor) -> torch.Tensor:
        s = self.norm_siglip(siglip_feat)
        d = self.norm_dinov2(dinov2_feat)
        return self.mlp(torch.cat([s, d], dim=-1))


# =====================================================================
# MODULE 2: MULTI-STREAM HYPERGRAPH TRANSFORMER (MS-HyperTR)
# =====================================================================
class MS_HyperTR_V2(nn.Module):
    """
    Processes Joints, Bones, and Motion streams simultaneously.
    Adds learned temporal-within-window and subject embeddings in addition to spatial joint embeddings.
    """
    def __init__(
        self,
        num_nodes: int = 25,
        window_size: int = 30,
        max_subjects: int = 2,
        in_dim: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
    ):
        super().__init__()
        self.joint_embed = nn.Linear(in_dim, hidden_dim)
        self.bone_embed = nn.Linear(in_dim, hidden_dim)
        self.motion_embed = nn.Linear(in_dim, hidden_dim)

        scale = 1.0 / math.sqrt(hidden_dim)
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, 1, 1, num_nodes, hidden_dim) * scale)
        self.temporal_pos = nn.Parameter(torch.randn(1, 1, window_size, 1, 1, hidden_dim) * scale)
        self.subject_pos = nn.Parameter(torch.randn(1, 1, 1, max_subjects, 1, hidden_dim) * scale)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

    def forward(self, physics_streams: torch.Tensor) -> torch.Tensor:
        # physics_streams: (B, T, 3, W, S, V, 3)
        B, T, _, W, S, V, _ = physics_streams.shape
        joints = physics_streams[:, :, 0]
        bones = physics_streams[:, :, 1]
        motion = physics_streams[:, :, 2]

        fused = self.joint_embed(joints) + self.bone_embed(bones) + self.motion_embed(motion)
        fused = (
            fused
            + self.spatial_pos[:, :, :, :, :V, :]
            + self.temporal_pos[:, :, :W, :, :, :]
            + self.subject_pos[:, :, :, :S, :, :]
        )

        flat_seq = fused.view(B * T, W * S * V, -1)
        out_seq = self.transformer(flat_seq)
        out_seq = out_seq.view(B, T, W, S, V, -1).mean(dim=4)  # pool over V -> (B, T, W, S, D)
        return out_seq.permute(0, 1, 3, 2, 4).contiguous()     # (B, T, S, W, D)


# =====================================================================
# MODULE 3: POOLING & MASKED CROSS-ATTENTION (STAGE 2 LLM READY)
# =====================================================================
class TemporalQueryPoolerV2(nn.Module):
    def __init__(self, input_dim: int = 256, embed_dim: int = 1024, num_queries: int = 4):
        super().__init__()
        self.num_queries = num_queries
        self.query_tokens = nn.Parameter(torch.randn(1, num_queries, embed_dim) / math.sqrt(embed_dim))
        self.kv_proj = nn.Linear(input_dim, embed_dim)
        self.cross_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, ms_hypertr_features: torch.Tensor) -> torch.Tensor:
        # (B, T, S, W, D) -> (B, T, num_queries, embed_dim)
        B, T, S, W, D = ms_hypertr_features.shape
        kv = self.kv_proj(ms_hypertr_features.view(B * T, S * W, D))
        queries = self.query_tokens.expand(B * T, -1, -1)
        pooled_out, _ = self.cross_attn(queries, kv, kv)
        return self.norm(pooled_out).view(B, T, self.num_queries, -1)


class MaskedDirectCrossAttention(nn.Module):
    """
    Scaled dot-product cross-attention supporting key_padding_mask (True = masked/absent token)
    so absent subjects' zeroed key-joint tokens never pollute Stage 2 LLM grounding.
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
        # query: (N, Q, D), key/value: (N, K, D), key_padding_mask: (N, K) bool (True=ignore)
        attn_scores = torch.bmm(query.float(), key.float().transpose(1, 2)) * self.scale
        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(key_padding_mask.unsqueeze(1), -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1).to(value.dtype)
        out = torch.bmm(attn_weights, value)
        return out, attn_weights


# =====================================================================
# MODULE 4: MASTER PHASE 1 -> STAGE 2 ARCHITECTURE (V2)
# =====================================================================
class PGMTPhase1V2(nn.Module):
    """
    PGMT v2 Dual-Stream Architecture built for S2-Balanced+ offline shards (T=6, 6x6 + native 24x24 key joints):
    - Trains DualStreamFusionProjector end-to-end on raw SigLIP + raw DINOv2 tokens.
    - Builds a 44-token spatially/anatomically-encoded visual memory bank per frame:
        36 person-cropped 6x6 grid tokens + up to 8 native 24x24 [Spine, Head, LHand, RHand] tokens.
    - Pathway A (Geometric Grounding): aligns pure kinematic queries to the balanced visual key target
        0.5 * mean(valid native 24x24 key-joint keys) + 0.5 * mean(6x6 grid keys),
        so BOTH fusion_projector and k_proj_geo are pre-aligned across all 44 tokens for Stage 2 LLM cross-attention.
    - Pathway B (Semantic Anchor): aligns pure kinematic queries to person-cropped SigLIP pooler_output
        (preserving 100% compatibility with SiglipTextModel for zero-shot evaluation).
    - Stage 2 LLM Mode (stage1_pretraining=False): cross-attends q_flat_geo over the full 44-token
        visual memory bank with subject masking, fuses with q_flat_sem, and projects to LLM hidden dim.
    """
    def __init__(
        self,
        vis_dim: int = 1024,
        grid_tokens: int = 36,
        num_key_joints: int = 4,
        max_subjects: int = 2,
        num_queries: int = 4,
        stage1_pretraining: bool = True,
        llm_dim: int = 4096,
    ):
        super().__init__()
        self.vis_dim = vis_dim
        self.grid_tokens = grid_tokens
        self.num_key_joints = num_key_joints
        self.max_subjects = max_subjects
        self.num_queries = num_queries
        self.stage1_pretraining = stage1_pretraining

        # 1. Trainable Dual-Vision Fusion (shared across 6x6 spatial grid and native 24x24 key joints)
        self.fusion_projector = DualStreamFusionProjector(
            siglip_dim=vis_dim, dinov2_dim=vis_dim, output_dim=vis_dim
        )

        # Learned 2D spatial grid positional embeddings & anatomical key-joint role embeddings
        pos_scale = 1.0 / math.sqrt(vis_dim)
        self.grid_pos_embed = nn.Parameter(torch.randn(1, grid_tokens, vis_dim) * pos_scale)
        self.joint_role_embed = nn.Parameter(
            torch.randn(1, max_subjects * num_key_joints, vis_dim) * pos_scale
        )

        # 2. Kinematic Backbone + Temporal Query Pooler
        self.kinematic_encoder = MS_HyperTR_V2(hidden_dim=256, max_subjects=max_subjects)
        self.temporal_pooler = TemporalQueryPoolerV2(
            input_dim=256, embed_dim=vis_dim, num_queries=num_queries
        )

        # 3. Pathway A: Geometric Grounding & Stage 2 Cross-Attention
        self.q_proj_geo = nn.Linear(vis_dim, vis_dim)
        self.k_proj_geo = nn.Linear(vis_dim, vis_dim)
        self.norm_q_geo = nn.LayerNorm(vis_dim)
        self.norm_kv_geo = nn.LayerNorm(vis_dim)
        self.cross_attn_geo = MaskedDirectCrossAttention(embed_dim=vis_dim)
        self.logit_scale_geo = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

        # 4. Pathway B: Pure Semantic SigLIP Anchor
        self.q_proj_sem = nn.Linear(vis_dim, vis_dim)
        self.norm_q_sem = nn.LayerNorm(vis_dim)
        self.logit_scale_sem = nn.Parameter(torch.ones([]) * math.log(1 / 0.07))

        # 5. Stage 2 LLM Multimodal Connector (2-layer MLP with pre-LayerNorm)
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

    def encode_kinematics(self, kinematic_streams: torch.Tensor):
        """
        Pure-skeleton forward pass (used in inductive k-NN, Linear Probe, and Zero-Shot eval
        without touching any visual features).
        Returns:
          q_flat_geo: (B*T, num_queries, D)
          q_flat_sem: (B*T, num_queries, D)
        """
        B, T = kinematic_streams.shape[:2]
        safe_kin = torch.nan_to_num(kinematic_streams, nan=0.0, posinf=0.0, neginf=0.0)
        ms_features = self.kinematic_encoder(safe_kin)
        ms_features = torch.nan_to_num(ms_features, nan=0.0, posinf=0.0, neginf=0.0)
        q_graph = self.temporal_pooler(ms_features)  # (B, T, Q, D)
        q_flat = q_graph.view(B * T, self.num_queries, self.vis_dim)

        q_flat_geo = self.norm_q_geo(self.q_proj_geo(q_flat))
        q_flat_sem = self.norm_q_sem(self.q_proj_sem(q_flat))
        return q_flat_geo, q_flat_sem

    def forward(self, batch: dict):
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

        # 1. Kinematic Graph Queries (pure skeleton)
        q_flat_geo, q_flat_sem = self.encode_kinematics(batch["kinematic_streams"])

        # 2. Trainable Dual-Vision Fusion on 6x6 Spatial Grid + Native 24x24 Key Joints
        s_grid_flat = siglip_grid.view(BT, P_grid, self.vis_dim)
        d_grid_flat = dinov2_grid.view(BT, P_grid, self.vis_dim)
        fused_grid = self.fusion_projector(s_grid_flat, d_grid_flat) + self.grid_pos_embed  # (BT, 36, D)

        s_jts_flat = siglip_joints.view(BT, J_tot, self.vis_dim)
        d_jts_flat = dinov2_joints.view(BT, J_tot, self.vis_dim)
        fused_jts = self.fusion_projector(s_jts_flat, d_jts_flat) + self.joint_role_embed   # (BT, 8, D)

        # Build exact validity mask for the 8 key-joint tokens (BT, 8)
        jts_valid = valid_subjects.view(BT, self.max_subjects, 1).expand(-1, -1, self.num_key_joints).reshape(BT, J_tot)
        # Mask absent subject tokens before concat
        fused_jts = fused_jts * jts_valid.unsqueeze(-1).to(fused_jts.dtype)

        # Unified 44-token visual memory bank for Stage 2 LLM cross-attention
        v_bank = torch.cat([fused_grid, fused_jts], dim=1)  # (BT, 44, D)
        v_norm = self.norm_kv_geo(v_bank)
        k_bank = self.k_proj_geo(v_norm)                    # (BT, 44, D)

        k_grid = k_bank[:, :P_grid, :]                      # (BT, 36, D)
        k_jts = k_bank[:, P_grid:, :]                       # (BT, 8, D)

        # 3. Pathway A Target: 0.5 * masked native 24x24 key-joint keys + 0.5 * 6x6 grid mean
        #    Both grid and key-joint visual tokens receive direct contrastive gradients without shortcuts!
        k_grid_mean = k_grid.mean(dim=1)                    # (BT, D)
        jts_weight = jts_valid.float().unsqueeze(-1)        # (BT, 8, 1)
        jts_denom = jts_weight.sum(dim=1)                   # (BT, 1)
        has_valid_jts = (jts_denom > 0).squeeze(-1)         # (BT,)
        k_jts_mean = (k_jts.float() * jts_weight).sum(dim=1) / jts_denom.clamp(min=1.0)
        # Fallback cleanly to grid mean on the rare 0.3% frames with no valid 2D subject
        k_jts_safe = torch.where(has_valid_jts.unsqueeze(-1), k_jts_mean, k_grid_mean.float())

        target_visual_geo = 0.5 * F.normalize(k_jts_safe, p=2, dim=-1, eps=1e-8) + 0.5 * F.normalize(k_grid_mean.float(), p=2, dim=-1, eps=1e-8)
        target_visual_geo = F.normalize(target_visual_geo, p=2, dim=-1, eps=1e-8)
        contrastive_graph_geo = F.normalize(q_flat_geo.mean(dim=1).float(), p=2, dim=-1, eps=1e-8)

        # 4. Pathway B Target: Pure Person-Cropped SigLIP Semantic Anchor
        target_visual_sem = F.normalize(siglip_global.view(BT, self.vis_dim).float(), p=2, dim=-1, eps=1e-8)
        contrastive_graph_sem = F.normalize(q_flat_sem.mean(dim=1).float(), p=2, dim=-1, eps=1e-8)

        safe_logit_scale_geo = torch.clamp(self.logit_scale_geo, max=4.6052).exp()
        safe_logit_scale_sem = torch.clamp(self.logit_scale_sem, max=4.6052).exp()

        # 5. Stage 2 LLM Cross-Attention Pathway
        llm_aligned_tokens = None
        attn_weights_geo = None
        if not self.stage1_pretraining:
            grid_valid = torch.ones((BT, P_grid), dtype=torch.bool, device=v_bank.device)
            bank_valid = torch.cat([grid_valid, jts_valid], dim=1)  # (BT, 44)
            key_padding_mask = ~bank_valid                           # True = masked out

            grounded_tokens_geo, attn_weights_geo = self.cross_attn_geo(
                query=q_flat_geo,
                key=k_bank,
                value=v_norm,
                key_padding_mask=key_padding_mask,
            )
            final_fused_tokens = self.norm_llm_in(grounded_tokens_geo + q_flat_sem)
            llm_aligned_tokens = self.llm_proj(final_fused_tokens).view(B, T * self.num_queries, -1)

        return {
            "llm_aligned_tokens": llm_aligned_tokens,
            "attn_weights_geo": attn_weights_geo,
            "info_nce_visual_geo": target_visual_geo,       # (B*T, D) fp32 normalized
            "info_nce_graph_geo": contrastive_graph_geo,    # (B*T, D) fp32 normalized
            "logit_scale_geo": safe_logit_scale_geo,
            "info_nce_visual_sem": target_visual_sem,       # (B*T, D) fp32 normalized
            "info_nce_graph_sem": contrastive_graph_sem,    # (B*T, D) fp32 normalized
            "logit_scale_sem": safe_logit_scale_sem,
        }
