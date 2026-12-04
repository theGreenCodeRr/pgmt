import os
import re
import math
import logging
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Official SynSE (ICIP 2021) / SMIE (ACM MM 2023) / PURLS (CVPR 2024) NTU-120 ZSL unseen splits.
# Stored as 0-indexed action IDs (NTU filename A### -> int(###) - 1):
# - 110/10 unseen (10 classes): A5 (drop), A14 (wear jacket), A38 (salute), A44 (touch head/headache),
#   A50 (punch/slap), A66 (juggle table tennis), A89 (put into bag), A96 (cross arms),
#   A100 (butt kicks), A107 (wield knife).
SYNSE_NTU120_UNSEEN_10 = (4, 13, 37, 43, 49, 65, 88, 95, 99, 106)

# - 96/24 unseen (24 classes): A6, A10, A12, A17, A19, A21, A23, A30, A36, A40, A46, A50,
#   A60, A69, A71, A82, A85, A88, A94, A95, A105, A114, A115, A120.
SYNSE_NTU120_UNSEEN_24 = (
    5, 9, 11, 16, 18, 20, 22, 29, 35, 39, 45, 49,
    59, 68, 70, 81, 84, 87, 93, 94, 104, 113, 114, 119,
)


class NTURGBD_Phase1V2Dataset(Dataset):
    """
    PGMT Phase 1 v2 (Path 3) Dataset (S2-Balanced+ Contiguous Shards):
    - Reads contiguous v2 shard dictionaries (mmap-friendly) produced by extract_offline_features_v2.py.
    - Supports unified protocols: 'all' (full-dataset Phase 1), 'xsub', and 'xset',
      plus strict zero-shot splits (zsl_classes: 0, 10, 24).
    - Parses raw .skeleton files with ghost-body filtering (matching visual extractor) and
      clip-consistent SpineBase root-centering (preserves temporal motion & 2-person relative geometry).
    - Uses non-redundant W=16 skeleton windows (matching NTU's median 11-frame anchor step) and
      returns exact per-frame/per-subject `subject_mask` so absent Subject 2 never pollutes attention.
    - Computes boundary-safe motion (zeroes velocity spikes when a subject enters/exits a window).
    - During training (`return_dual_views=True`), emits three synchronized skeleton views:
        * `kinematic_streams`       (clean view -> EMA teacher)
        * `kinematic_streams_mild`  (mild 3D aug -> Cross-Modal grounding heads)
        * `kinematic_streams_heavy` (heavy 3D yaw/pitch/roll/shear/scale/temporal aug -> Skeleton-SSL + MAMP)
    """

    def __init__(
        self,
        shard_data: dict,
        skeleton_dir: str = None,
        protocol: str = "all",
        split: str = "all",
        zsl_classes: int = 0,
        window_size: int = 16,
        max_subjects: int = 2,
        center_skeleton: bool = True,
        filter_ghost_bodies: bool = True,
        skeleton_only: bool = False,
        augment: bool = False,
        return_dual_views: bool = False,
    ):
        super().__init__()

        if skeleton_dir is None:
            slurm_tmp = os.environ.get("SLURM_TMPDIR", "/tmp")
            cand = os.path.join(slurm_tmp, "skeleton_cache")
            if os.path.exists(cand):
                self.skeleton_dir = cand
            else:
                self.skeleton_dir = "/tmp/skeleton_cache"
        else:
            self.skeleton_dir = os.path.normpath(skeleton_dir)

        if not os.path.exists(self.skeleton_dir):
            raise FileNotFoundError(
                f"[!] FATAL: Skeleton directory not found at '{self.skeleton_dir}'. "
                f"Ensure SLURM stages skeletons or pass --skeleton_dir."
            )

        self.shard_data = shard_data
        self.protocol = protocol.lower()
        self.split = split.lower()
        self.zsl_classes = int(zsl_classes)
        self.window_size = int(window_size)
        self.max_subjects = int(max_subjects)
        self.num_joints = 25
        self.center_skeleton = center_skeleton
        self.filter_ghost_bodies = filter_ghost_bodies
        self.skeleton_only = skeleton_only
        self.augment = augment
        self.return_dual_views = return_dual_views

        # NTU Kinect v2 Bone Connectivity (Target -> Source)
        self.bone_pairs = [
            (1, 0), (20, 1), (2, 20), (3, 2), (20, 4), (4, 5), (5, 6), (6, 7),
            (20, 8), (8, 9), (9, 10), (10, 11), (0, 12), (12, 13), (13, 14),
            (14, 15), (0, 16), (16, 17), (17, 18), (18, 19), (22, 21),
            (7, 22), (24, 23), (11, 24),
        ]

        # Official NTU-120 Cross-Subject (X-Sub) Train Subject IDs (53 Subjects)
        self.ntu120_train_subjects = {
            1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35,
            38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78,
            80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
        }

        if self.zsl_classes == 10:
            self.unseen_classes = set(SYNSE_NTU120_UNSEEN_10)
        elif self.zsl_classes == 24:
            self.unseen_classes = set(SYNSE_NTU120_UNSEEN_24)
        else:
            self.unseen_classes = set()

        self.indices, self.sample_ids, self.actions = self._filter_shard()
        logger.info(
            f"[*] Shard Filtered ({self.protocol.upper()} | {self.split.upper()} | "
            f"ZSL: {self.zsl_classes} | W={self.window_size}). Valid Samples: {len(self.indices)}"
        )

    @staticmethod
    def _parse_filename(sample_id: str):
        m = re.search(r"S(\d{3})C(\d{3})P(\d{3})R\d{3}A(\d{3})", sample_id)
        if not m:
            return None
        return {
            "setup": int(m.group(1)),
            "camera": int(m.group(2)),
            "subject": int(m.group(3)),
            "action": int(m.group(4)) - 1,  # 0-indexed (0..119)
        }

    def _filter_shard(self):
        valid_indices = []
        valid_ids = []
        valid_actions = []

        sample_ids = self.shard_data["sample_ids"]
        for row_idx, sid in enumerate(sample_ids):
            meta = self._parse_filename(sid)
            if meta is None:
                continue

            # 1. Protocol & Split filtering
            if self.protocol != "all" and self.split != "all":
                if self.protocol == "xsub":
                    is_train = meta["subject"] in self.ntu120_train_subjects
                elif self.protocol == "xset":
                    is_train = (meta["setup"] % 2 == 0)
                else:
                    raise ValueError(f"Unsupported protocol: {self.protocol}")

                if self.split == "train" and not is_train:
                    continue
                if self.split == "test" and is_train:
                    continue

            # 2. Zero-Shot class masking
            if self.zsl_classes > 0:
                is_unseen = meta["action"] in self.unseen_classes
                if self.split == "train" and is_unseen:
                    continue
                if self.split == "test" and not is_unseen:
                    continue

            valid_indices.append(row_idx)
            valid_ids.append(sid)
            valid_actions.append(meta["action"])

        return valid_indices, valid_ids, valid_actions

    def _parse_ntu_skeleton_clean(self, skel_path: str):
        """
        Parses 3D skeleton coordinates with ghost-body filtering (consistent with
        extract_offline_features_v2.py) and clip-level SpineBase root-centering.
        Returns:
          kinematics:   torch.FloatTensor of shape (num_frames, max_subjects, 25, 3)
          present_mask: torch.BoolTensor  of shape (num_frames, max_subjects)
        """
        with open(skel_path, "r") as f:
            lines = f.readlines()

        if not lines:
            raise ValueError(f"Empty skeleton file: {skel_path}")

        num_frames = int(lines[0].strip())
        if num_frames <= 0:
            raise ValueError(f"Zero-frame skeleton: {skel_path}")

        tracks_3d = defaultdict(dict)
        tracks_2d = defaultdict(dict)
        raw_kinematics = None if self.filter_ghost_bodies else np.zeros(
            (num_frames, self.max_subjects, self.num_joints, 3), dtype=np.float32
        )

        line_idx = 1
        for f_idx in range(num_frames):
            if line_idx >= len(lines):
                break
            num_bodies = int(lines[line_idx].strip())
            line_idx += 1

            for b_idx in range(num_bodies):
                if line_idx >= len(lines):
                    break
                header = lines[line_idx].strip().split()
                body_id = header[0] if header else f"b{b_idx}"
                line_idx += 1

                if line_idx >= len(lines):
                    break
                num_joints_in_body = int(lines[line_idx].strip())
                line_idx += 1

                j3d = np.zeros((self.num_joints, 3), dtype=np.float32)
                j2d = np.full((self.num_joints, 2), np.nan, dtype=np.float32)
                for j_idx in range(num_joints_in_body):
                    if line_idx >= len(lines):
                        break
                    parts = lines[line_idx].strip().split()
                    line_idx += 1
                    if j_idx < self.num_joints and len(parts) >= 7:
                        vals = [float(x) for x in parts[:7]]
                        j3d[j_idx, :] = vals[0:3]
                        j2d[j_idx, :] = vals[5:7]

                if self.filter_ghost_bodies:
                    tracks_3d[body_id][f_idx] = j3d
                    tracks_2d[body_id][f_idx] = j2d
                elif b_idx < self.max_subjects:
                    raw_kinematics[f_idx, b_idx] = j3d

        if not self.filter_ghost_bodies:
            kinematics = raw_kinematics
            present_mask = (np.abs(kinematics).sum(axis=(-1, -2)) > 1e-6)
        else:
            scored_bodies = []
            for body_id, frame_map_3d in tracks_3d.items():
                frame_ids = sorted(frame_map_3d.keys())
                n_obs = len(frame_ids)
                if n_obs == 0:
                    continue

                arr3d = np.stack([frame_map_3d[fi] for fi in frame_ids], axis=0)
                arr2d = np.stack([tracks_2d[body_id][fi] for fi in frame_ids], axis=0)

                finite_3d = np.isfinite(arr3d).all(axis=-1)
                if not finite_3d.any():
                    continue

                valid_pts_3d = arr3d[finite_3d]
                median_z = float(np.median(valid_pts_3d[:, 2]))
                if not (0.4 <= median_z <= 6.0):
                    continue

                with np.errstate(all="ignore"):
                    frame_y_span = np.nanmax(arr3d[:, :, 1], axis=1) - np.nanmin(arr3d[:, :, 1], axis=1)
                    frame_x_span = np.nanmax(arr3d[:, :, 0], axis=1) - np.nanmin(arr3d[:, :, 0], axis=1)
                median_y_span = float(np.nanmedian(frame_y_span)) if np.isfinite(frame_y_span).any() else 0.0
                median_x_span = float(np.nanmedian(frame_x_span)) if np.isfinite(frame_x_span).any() else 0.0

                valid_2d_mask = (
                    np.isfinite(arr2d).all(axis=-1)
                    & (arr2d[:, :, 0] > 0.0) & (arr2d[:, :, 0] < 1920.0)
                    & (arr2d[:, :, 1] > 0.0) & (arr2d[:, :, 1] < 1080.0)
                )
                if float(valid_2d_mask.mean()) < 0.2:
                    continue

                pts2d = arr2d[valid_2d_mask]
                span_2d = float(max(pts2d[:, 0].max() - pts2d[:, 0].min(), pts2d[:, 1].max() - pts2d[:, 1].min()))

                if n_obs > 1:
                    diffs = np.diff(arr3d, axis=0)
                    diffs = np.where(np.isfinite(diffs), diffs, 0.0)
                    motion_energy = float(np.linalg.norm(diffs, axis=-1).mean(axis=-1).sum())
                else:
                    motion_energy = 0.0

                presence_ratio = n_obs / max(1, num_frames)
                is_human_like = (
                    (0.25 <= median_y_span <= 2.5)
                    and (span_2d >= 60.0)
                    and (presence_ratio >= 0.15)
                )
                score = (median_x_span + median_y_span) * presence_ratio + 0.5 * motion_energy
                scored_bodies.append((is_human_like, score, presence_ratio, motion_energy, body_id))

            scored_bodies.sort(key=lambda x: (x[0], x[1]), reverse=True)

            selected_ids = []
            if scored_bodies:
                selected_ids.append(scored_bodies[0][4])
                if len(scored_bodies) > 1 and self.max_subjects >= 2:
                    top_score = scored_bodies[0][1]
                    cand_human, cand_score, cand_pres, cand_motion, cand_id = scored_bodies[1]
                    if cand_human and cand_pres >= 0.25 and (cand_score >= 0.20 * top_score or cand_motion >= 0.35):
                        selected_ids.append(cand_id)

            kinematics = np.zeros((num_frames, self.max_subjects, self.num_joints, 3), dtype=np.float32)
            present_mask = np.zeros((num_frames, self.max_subjects), dtype=bool)
            for s_idx, bid in enumerate(selected_ids[:self.max_subjects]):
                for f_idx, j3d in tracks_3d[bid].items():
                    if f_idx < num_frames:
                        kinematics[f_idx, s_idx] = j3d
                        present_mask[f_idx, s_idx] = True

        # Replace any stray NaN/Inf in coordinates before centering
        kinematics = np.nan_to_num(kinematics, nan=0.0, posinf=0.0, neginf=0.0)

        # Clip-level SpineBase root-centering:
        # Subtract Subject 0's initial valid frame SpineBase (joint 0) from all present bodies/frames.
        if self.center_skeleton and present_mask.any():
            subj0_frames = np.where(present_mask[:, 0])[0]
            if len(subj0_frames) > 0:
                origin = kinematics[subj0_frames[0], 0, 0, :].copy()
            else:
                any_f, any_s = np.where(present_mask)
                origin = kinematics[any_f[0], any_s[0], 0, :].copy()

            kinematics[present_mask] = kinematics[present_mask] - origin[None, :]

        return torch.from_numpy(kinematics), torch.from_numpy(present_mask)

    @staticmethod
    def _rotation_matrix_xyz(rx: float, ry: float, rz: float) -> torch.Tensor:
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)

        Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=torch.float32)
        Ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float32)
        Rz = torch.tensor([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        return (Rz @ Ry @ Rx).contiguous()

    def _augment_skeleton_clip(
        self,
        kinematics: torch.Tensor,
        present_mask: torch.Tensor,
        mode: str = "mild",
    ) -> torch.Tensor:
        """
        Applies physically consistent 3D spatial augmentations to a full clip (F, S, V, 3)
        BEFORE computing bones & motion, strictly preserving zero coordinates on absent subjects.
          - mode='mild':  mild yaw (±15°), scale (0.90-1.10x), noise (σ=0.005).
                          Safe for cross-modal alignment to 2D visual features.
          - mode='heavy': full 360° yaw (±180°), pitch/roll (±15°), 3D shear (±0.15),
                          scale (0.80-1.20x), noise (σ=0.01).
                          Forces viewpoint- and anthropometry-invariant 3D kinematics in SSL/MAMP.
        """
        aug = kinematics.clone()
        if not present_mask.any():
            return aug

        if mode == "mild":
            yaw = float(np.random.uniform(-math.radians(15.0), math.radians(15.0)))
            pitch = float(np.random.uniform(-math.radians(5.0), math.radians(5.0)))
            roll = float(np.random.uniform(-math.radians(5.0), math.radians(5.0)))
            scale = float(np.random.uniform(0.90, 1.10))
            noise_std = 0.005
            transform = self._rotation_matrix_xyz(pitch, yaw, roll) * scale
        elif mode == "heavy":
            yaw = float(np.random.uniform(-math.pi, math.pi))
            pitch = float(np.random.uniform(-math.radians(15.0), math.radians(15.0)))
            roll = float(np.random.uniform(-math.radians(15.0), math.radians(15.0)))
            scale = float(np.random.uniform(0.80, 1.20))
            noise_std = 0.01
            rot = self._rotation_matrix_xyz(pitch, yaw, roll)
            # 3D shear matrix (standard in skeleton SSL: AimCLR / ActCLR / HiCLR)
            s = np.random.uniform(-0.15, 0.15, size=6).astype(np.float32)
            shear = torch.tensor([
                [1.0, s[0], s[1]],
                [s[2], 1.0, s[3]],
                [s[4], s[5], 1.0],
            ], dtype=torch.float32)
            transform = (shear @ rot) * scale
        else:
            return aug

        # Apply linear 3D transform to present frames/subjects
        aug = torch.matmul(aug, transform.T)
        if noise_std > 0.0:
            aug = aug + torch.randn_like(aug) * noise_std

        # Keep absent subjects strictly zero
        aug = aug * present_mask.unsqueeze(-1).unsqueeze(-1).to(aug.dtype)
        return aug

    def _compute_kinematic_physics(
        self,
        joints_window: torch.Tensor,
        mask_window: torch.Tensor,
    ) -> torch.Tensor:
        """
        joints_window: (W, S, V, 3), mask_window: (W, S) bool
        Returns (3, W, S, V, 3) = [Joints, Bones, Motion] with boundary-safe motion
        (zeroes velocity spikes when a subject enters/exits mid-window).
        """
        bones = torch.zeros_like(joints_window)
        for target, source in self.bone_pairs:
            bones[:, :, target, :] = joints_window[:, :, target, :] - joints_window[:, :, source, :]

        padded_joints = torch.cat([joints_window[0:1], joints_window], dim=0)
        motion = padded_joints[1:] - padded_joints[:-1]

        # Zero motion whenever either current or previous frame lacks the subject
        padded_mask = torch.cat([mask_window[0:1], mask_window], dim=0)
        valid_transition = (padded_mask[1:] & padded_mask[:-1]).unsqueeze(-1).unsqueeze(-1).to(motion.dtype)
        motion = motion * valid_transition

        # Strictly zero absent subjects across all 3 streams
        valid_cur = mask_window.unsqueeze(-1).unsqueeze(-1).to(joints_window.dtype)
        joints_clean = joints_window * valid_cur
        bones_clean = bones * valid_cur
        return torch.stack([joints_clean, bones_clean, motion], dim=0)

    def _extract_skeleton_window(
        self,
        kinematics: torch.Tensor,
        present_mask: torch.Tensor,
        anchor_idx: int,
        total_frames: int,
    ):
        anchor_idx = max(0, min(total_frames - 1, int(anchor_idx)))
        half_win = self.window_size // 2
        start_idx = max(0, anchor_idx - half_win)
        end_idx = min(total_frames, anchor_idx + half_win + (self.window_size % 2))

        skel_win = kinematics[start_idx:end_idx]
        mask_win = present_mask[start_idx:end_idx]

        if skel_win.shape[0] < self.window_size:
            pad_length = self.window_size - skel_win.shape[0]
            if start_idx == 0:
                skel_pad = skel_win[0:1].repeat(pad_length, 1, 1, 1)
                mask_pad = mask_win[0:1].repeat(pad_length, 1)
                skel_win = torch.cat([skel_pad, skel_win], dim=0)
                mask_win = torch.cat([mask_pad, mask_win], dim=0)
            else:
                skel_pad = skel_win[-1:].repeat(pad_length, 1, 1, 1)
                mask_pad = mask_win[-1:].repeat(pad_length, 1)
                skel_win = torch.cat([skel_win, skel_pad], dim=0)
                mask_win = torch.cat([mask_win, mask_pad], dim=0)

        return skel_win, mask_win

    def _build_streams_for_anchors(
        self,
        kinematics: torch.Tensor,
        present_mask: torch.Tensor,
        anchor_indices: list,
        total_frames: int,
        temporal_jitter: int = 0,
    ):
        if temporal_jitter > 0:
            jittered = [
                max(0, min(total_frames - 1, int(a) + int(np.random.randint(-temporal_jitter, temporal_jitter + 1))))
                for a in anchor_indices
            ]
            # Preserve chronological ordering across T=6 frames
            jittered.sort()
            anchors = jittered
        else:
            anchors = anchor_indices

        physics_streams = []
        subject_masks = []
        for anchor in anchors:
            skel_win, mask_win = self._extract_skeleton_window(kinematics, present_mask, anchor, total_frames)
            physics_streams.append(self._compute_kinematic_physics(skel_win, mask_win))
            subject_masks.append(mask_win)

        return torch.stack(physics_streams), torch.stack(subject_masks)  # (T, 3, W, S, 25, 3), (T, W, S)

    def __getitem__(self, idx):
        for attempt in range(5):
            cur = (idx + attempt) % len(self.indices)
            row_idx = self.indices[cur]
            sample_id = self.sample_ids[cur]
            action_label = self.actions[cur]
            skel_path = os.path.join(self.skeleton_dir, f"{sample_id}.skeleton")

            try:
                if not os.path.exists(skel_path):
                    raise FileNotFoundError(f"Missing skeleton file: {skel_path}")

                kin_clean, present_mask = self._parse_ntu_skeleton_clean(skel_path)
                total_frames = kin_clean.shape[0]
                if total_frames <= 0:
                    raise ValueError("Skeleton contains 0 frames")

                # Synchronize strictly to the exact video frame indices saved in the v2 shard!
                frame_indices = self.shard_data["frame_indices"][row_idx].tolist()

                if self.return_dual_views:
                    # 1) Clean view (for EMA teacher)
                    streams_clean, mask_clean = self._build_streams_for_anchors(
                        kin_clean, present_mask, frame_indices, total_frames, temporal_jitter=0
                    )
                    # 2) Mild view (for Cross-Modal student heads)
                    kin_mild = self._augment_skeleton_clip(kin_clean, present_mask, mode="mild")
                    streams_mild, mask_mild = self._build_streams_for_anchors(
                        kin_mild, present_mask, frame_indices, total_frames, temporal_jitter=2
                    )
                    # 3) Heavy view (for 3D View/Scale-Invariant Skeleton-SSL + MAMP)
                    kin_heavy = self._augment_skeleton_clip(kin_clean, present_mask, mode="heavy")
                    streams_heavy, mask_heavy = self._build_streams_for_anchors(
                        kin_heavy, present_mask, frame_indices, total_frames, temporal_jitter=4
                    )

                    out = {
                        "sample_id": sample_id,
                        "action_label": action_label,
                        "kinematic_streams": streams_clean,          # (6, 3, W, 2, 25, 3) fp32
                        "subject_mask": mask_clean,                  # (6, W, 2) bool
                        "kinematic_streams_mild": streams_mild,      # (6, 3, W, 2, 25, 3) fp32
                        "subject_mask_mild": mask_mild,              # (6, W, 2) bool
                        "kinematic_streams_heavy": streams_heavy,    # (6, 3, W, 2, 25, 3) fp32
                        "subject_mask_heavy": mask_heavy,            # (6, W, 2) bool
                    }
                else:
                    kin_use = self._augment_skeleton_clip(kin_clean, present_mask, mode="mild") if self.augment else kin_clean
                    jitter = 2 if self.augment else 0
                    streams, mask = self._build_streams_for_anchors(
                        kin_use, present_mask, frame_indices, total_frames, temporal_jitter=jitter
                    )
                    out = {
                        "sample_id": sample_id,
                        "action_label": action_label,
                        "kinematic_streams": streams,                # (6, 3, W, 2, 25, 3) fp32
                        "subject_mask": mask,                        # (6, W, 2) bool
                    }

                if not self.skeleton_only:
                    out.update({
                        "siglip_grid": self.shard_data["siglip_grid"][row_idx].clone(),      # (6, 36, 1024) bf16
                        "dinov2_grid": self.shard_data["dinov2_grid"][row_idx].clone(),      # (6, 36, 1024) bf16
                        "siglip_joints": self.shard_data["siglip_joints"][row_idx].clone(),  # (6, 2, 4, 1024) bf16
                        "dinov2_joints": self.shard_data["dinov2_joints"][row_idx].clone(),  # (6, 2, 4, 1024) bf16
                        "siglip_global": self.shard_data["siglip_global"][row_idx].clone(),  # (6, 1024) bf16
                        "dinov2_cls": self.shard_data["dinov2_cls"][row_idx].clone(),        # (6, 1024) bf16
                        "anchors_2d": self.shard_data["anchors_2d"][row_idx].clone(),        # (6, 2, 25, 2) fp16
                        "valid_subjects": self.shard_data["valid_subjects"][row_idx].clone(),# (6, 2) bool
                    })
                return out
            except Exception as e:
                logger.debug(f"Failed to load {skel_path}: {e}")
                continue

        raise RuntimeError(
            f"[!] FATAL: Failed to load valid skeleton data after 5 retries. Check {self.skeleton_dir}."
        )

    def __len__(self):
        return len(self.indices)
