import os
import re
import logging
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class NTURGBD_Phase1V2Dataset(Dataset):
    """
    PGMT Phase 1 v2 Dataset (S2-Balanced+ Contiguous Shards):
    - Reads contiguous v2 shard dictionaries (mmap-friendly) produced by extract_offline_features_v2.py.
    - Supports unified protocols: 'all' (full-dataset Phase 1), 'xsub', and 'xset',
      plus strict zero-shot splits (zsl_classes: 0, 10, 24).
    - Parses raw .skeleton files with ghost-body filtering (matching visual extractor) and
      clip-consistent SpineBase root-centering (preserves temporal motion & 2-person relative geometry).
    - Synchronizes all T=6 kinematic windows to the exact saved video `frame_indices`.
    """

    def __init__(
        self,
        shard_data: dict,
        skeleton_dir: str = None,
        protocol: str = "all",
        split: str = "all",
        zsl_classes: int = 0,
        window_size: int = 30,
        max_subjects: int = 2,
        center_skeleton: bool = True,
        filter_ghost_bodies: bool = True,
        skeleton_only: bool = False,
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
            self.unseen_classes = set(range(110, 120))
        elif self.zsl_classes == 24:
            self.unseen_classes = set(range(96, 120))
        else:
            self.unseen_classes = set()

        self.indices, self.sample_ids, self.actions = self._filter_shard()
        logger.info(
            f"[*] Shard Filtered ({self.protocol.upper()} | {self.split.upper()} | "
            f"ZSL: {self.zsl_classes}). Valid Samples: {len(self.indices)}"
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
        Returns torch.FloatTensor of shape (num_frames, max_subjects, 25, 3).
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
        # This removes room-position bias while preserving temporal translation and 2-person relative distance.
        if self.center_skeleton and present_mask.any():
            subj0_frames = np.where(present_mask[:, 0])[0]
            if len(subj0_frames) > 0:
                origin = kinematics[subj0_frames[0], 0, 0, :].copy()  # (3,)
            else:
                any_f, any_s = np.where(present_mask)
                origin = kinematics[any_f[0], any_s[0], 0, :].copy()

            kinematics[present_mask] = kinematics[present_mask] - origin[None, :]

        return torch.from_numpy(kinematics)

    def _compute_kinematic_physics(self, joints_window: torch.Tensor) -> torch.Tensor:
        """
        joints_window: (W, S, V, 3) -> returns (3, W, S, V, 3) = [Joints, Bones, Motion].
        """
        bones = torch.zeros_like(joints_window)
        for target, source in self.bone_pairs:
            bones[:, :, target, :] = joints_window[:, :, target, :] - joints_window[:, :, source, :]

        padded_joints = torch.cat([joints_window[0:1], joints_window], dim=0)
        motion = padded_joints[1:] - padded_joints[:-1]
        return torch.stack([joints_window, bones, motion], dim=0)

    def _extract_skeleton_window(self, kinematics: torch.Tensor, anchor_idx: int, total_frames: int) -> torch.Tensor:
        anchor_idx = max(0, min(total_frames - 1, int(anchor_idx)))
        half_win = self.window_size // 2
        start_idx = max(0, anchor_idx - half_win)
        end_idx = min(total_frames, anchor_idx + half_win + (self.window_size % 2))

        skel_win = kinematics[start_idx:end_idx]
        if skel_win.shape[0] < self.window_size:
            pad_length = self.window_size - skel_win.shape[0]
            if start_idx == 0:
                padding = skel_win[0:1].repeat(pad_length, 1, 1, 1)
                skel_win = torch.cat([padding, skel_win], dim=0)
            else:
                padding = skel_win[-1:].repeat(pad_length, 1, 1, 1)
                skel_win = torch.cat([skel_win, padding], dim=0)

        return skel_win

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

                kinematics = self._parse_ntu_skeleton_clean(skel_path)
                total_frames = kinematics.shape[0]
                if total_frames <= 0:
                    raise ValueError("Skeleton contains 0 frames")

                # Synchronize strictly to the exact video frame indices saved in the v2 shard!
                frame_indices = self.shard_data["frame_indices"][row_idx].tolist()
                physics_streams = []
                for anchor in frame_indices:
                    skel_win = self._extract_skeleton_window(kinematics, anchor, total_frames)
                    physics_streams.append(self._compute_kinematic_physics(skel_win))

                out = {
                    "sample_id": sample_id,
                    "action_label": action_label,
                    "kinematic_streams": torch.stack(physics_streams),                       # (6, 3, 30, 2, 25, 3) fp32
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
