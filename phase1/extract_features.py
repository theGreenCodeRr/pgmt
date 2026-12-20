import os
import re
import gc
import json
import time
import math
import random
import argparse
import logging
from collections import defaultdict

# Route caches away from /home and avoid unnecessary HF Hub network calls
os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import SiglipVisionModel
from tqdm import tqdm

cv2.setNumThreads(0)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Exact backbone normalization constants
SIGLIP_MEAN = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)
SIGLIP_STD = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32).view(3, 1, 1)
DINOV2_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
DINOV2_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

# NTU Kinect v2 anatomical landmarks for native 24x24 sampling:
# 0: SpineBase, 3: Head, 7: LeftHand, 11: RightHand
KEY_JOINT_INDICES = [0, 3, 7, 11]


def parse_action_id(sample_id: str):
    m = re.search(r"A(\d{3})", sample_id)
    return int(m.group(1)) - 1 if m else -1


def get_temporal_anchors(total_frames: int, num_frames: int):
    if total_frames <= 0:
        return [0] * num_frames
    if total_frames < num_frames:
        base = list(range(total_frames))
        return base + [total_frames - 1] * (num_frames - total_frames)
    step = total_frames / num_frames
    return [min(total_frames - 1, int(step / 2.0 + i * step)) for i in range(num_frames)]


def parse_skeleton_2d_and_filter_bodies(skel_path: str, max_subjects: int = 2):
    """
    Lightweight skeleton parser for offline visual extraction:
    - Tracks bodies by bodyID across frames.
    - Rejects static Kinect ghost bodies using 3D depth/height sanity + 2D spread + motion energy.
    Returns:
      num_frames (int),
      joints_2d (np.ndarray float32, shape (num_frames, max_subjects, 25, 2) in 1920x1080 RGB pixels; NaN if missing),
      valid_subjects (np.ndarray bool, shape (num_frames, max_subjects)),
      num_selected_bodies (int)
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

    line_idx = 1
    for f_idx in range(num_frames):
        if line_idx >= len(lines):
            break
        num_bodies = int(lines[line_idx].strip())
        line_idx += 1

        for _ in range(num_bodies):
            if line_idx >= len(lines):
                break
            body_header = lines[line_idx].strip().split()
            body_id = body_header[0] if body_header else "unknown"
            line_idx += 1

            if line_idx >= len(lines):
                break
            num_joints = int(lines[line_idx].strip())
            line_idx += 1

            j3d = np.full((25, 3), np.nan, dtype=np.float32)
            j2d = np.full((25, 2), np.nan, dtype=np.float32)

            for j_idx in range(num_joints):
                if line_idx >= len(lines):
                    break
                parts = lines[line_idx].strip().split()
                line_idx += 1
                if j_idx < 25 and len(parts) >= 7:
                    vals = [float(x) for x in parts[:7]]
                    j3d[j_idx, 0:3] = vals[0:3]
                    j2d[j_idx, 0:2] = vals[5:7]

            tracks_3d[body_id][f_idx] = j3d
            tracks_2d[body_id][f_idx] = j2d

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
        if len(scored_bodies) > 1 and max_subjects >= 2:
            top_score = scored_bodies[0][1]
            cand_human, cand_score, cand_pres, cand_motion, cand_id = scored_bodies[1]
            if cand_human and cand_pres >= 0.25 and (cand_score >= 0.20 * top_score or cand_motion >= 0.35):
                selected_ids.append(cand_id)

    joints_2d = np.full((num_frames, max_subjects, 25, 2), np.nan, dtype=np.float32)
    valid_subjects = np.zeros((num_frames, max_subjects), dtype=bool)

    for s_idx, bid in enumerate(selected_ids[:max_subjects]):
        for f_idx, j2d in tracks_2d[bid].items():
            if f_idx < num_frames:
                joints_2d[f_idx, s_idx] = j2d
                valid_subjects[f_idx, s_idx] = True

    return num_frames, joints_2d, valid_subjects, len(selected_ids)


def compute_clip_union_square_crop(joints_2d_anchors: np.ndarray, img_w: int = 1920, img_h: int = 1080,
                                   pad_ratio: float = 0.25, min_side: int = 256):
    """
    Computes a single clip-consistent square crop box (x1, y1, side) in pixel space
    covering all valid 2D joints across anchor frames and active subjects.
    """
    pts = joints_2d_anchors.reshape(-1, 2)
    valid = (
        np.isfinite(pts).all(axis=-1)
        & (pts[:, 0] >= 1.0) & (pts[:, 0] <= img_w - 1.0)
        & (pts[:, 1] >= 1.0) & (pts[:, 1] <= img_h - 1.0)
    )
    pts = pts[valid]

    if pts.shape[0] < 5:
        side = float(min(img_w, img_h))
        x1 = (img_w - side) / 2.0
        y1 = (img_h - side) / 2.0
        return x1, y1, side, True

    x_min = float(np.percentile(pts[:, 0], 1))
    x_max = float(np.percentile(pts[:, 0], 99))
    y_min = float(np.percentile(pts[:, 1], 1))
    y_max = float(np.percentile(pts[:, 1], 99))

    bw = max(1.0, x_max - x_min)
    bh = max(1.0, y_max - y_min)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    side = max(bw, bh) * (1.0 + 2.0 * pad_ratio)
    side = max(float(min_side), min(float(img_w), side))

    x1 = cx - side / 2.0
    y1 = cy - side / 2.0

    if side <= img_w:
        x1 = max(0.0, min(float(img_w) - side, x1))
    else:
        x1 = (img_w - side) / 2.0

    if side <= img_h:
        y1 = max(0.0, min(float(img_h) - side, y1))
    else:
        y1 = (img_h - side) / 2.0

    return float(x1), float(y1), float(side), False


def crop_square_with_pad(frame_rgb: np.ndarray, x1: float, y1: float, side: float) -> np.ndarray:
    img_h, img_w = frame_rgb.shape[:2]
    ix1 = int(round(x1))
    iy1 = int(round(y1))
    iside = max(1, int(round(side)))
    ix2 = ix1 + iside
    iy2 = iy1 + iside

    if ix1 >= 0 and iy1 >= 0 and ix2 <= img_w and iy2 <= img_h:
        return frame_rgb[iy1:iy2, ix1:ix2]

    canvas = np.full((iside, iside, 3), 128, dtype=np.uint8)
    src_x1 = max(0, ix1)
    src_y1 = max(0, iy1)
    src_x2 = min(img_w, ix2)
    src_y2 = min(img_h, iy2)

    dst_x1 = src_x1 - ix1
    dst_y1 = src_y1 - iy1
    dst_x2 = dst_x1 + (src_x2 - src_x1)
    dst_y2 = dst_y1 + (src_y2 - src_y1)

    if src_x2 > src_x1 and src_y2 > src_y1:
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = frame_rgb[src_y1:src_y2, src_x1:src_x2]
    return canvas


def decode_video_frames_sequential(rgb_path: str, anchor_indices: list):
    """
    Decodes target frames in one sequential forward pass (cap.grab + cap.retrieve).
    Returns (frames_rgb_list_or_None, clamped_indices).
    """
    cap = cv2.VideoCapture(rgb_path)
    if not cap.isOpened():
        return None, anchor_indices

    try:
        vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        clamped = [min(idx, vid_frames - 1) if vid_frames > 0 else idx for idx in anchor_indices]
        needed = set(clamped)
        max_idx = max(needed)
        decoded = {}

        cur_idx = 0
        while cur_idx <= max_idx:
            if not cap.grab():
                break
            if cur_idx in needed:
                ret, frame = cap.retrieve()
                if ret and frame is not None:
                    decoded[cur_idx] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            cur_idx += 1

        if any(idx not in decoded for idx in clamped):
            return None, clamped

        return [decoded[idx] for idx in clamped], clamped
    finally:
        cap.release()


def resize_and_normalize_pil(img_rgb: np.ndarray, size: int, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    pil_img = Image.fromarray(img_rgb)
    resized = pil_img.resize((size, size), Image.Resampling.BICUBIC)
    t = torch.from_numpy(np.asarray(resized, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0
    return (t - mean) / std


def build_shuffled_dataset_index(skeleton_dir: str, rgb_dir: str, seed: int = 42):
    """
    O(1)-stat fast NAS indexer: uses single os.listdir() per directory instead of 114k os.path.exists() calls.
    Deterministically shuffles all valid samples so every shard has a balanced class/subject/setup distribution.
    """
    t0 = time.time()
    skel_names = sorted([f for f in os.listdir(skeleton_dir) if f.endswith(".skeleton")])
    rgb_set = set(os.listdir(rgb_dir))

    samples = []
    missing_rgb = 0
    for sf in skel_names:
        sample_id = sf[:-9]  # strip '.skeleton'
        rgb_name = f"{sample_id}_rgb.avi"
        if rgb_name not in rgb_set:
            alt_name = f"{sample_id}.avi"
            if alt_name in rgb_set:
                rgb_name = alt_name
            else:
                missing_rgb += 1
                continue

        samples.append({
            "sample_id": sample_id,
            "skeleton_path": os.path.join(skeleton_dir, sf),
            "rgb_path": os.path.join(rgb_dir, rgb_name),
        })

    rng = random.Random(seed)
    rng.shuffle(samples)
    logger.info(
        f"[*] Indexed {len(samples)} valid aligned pairs (skipped {missing_rgb} without RGB) "
        f"in {time.time() - t0:.2f}s (shuffled seed={seed})."
    )
    return samples


class OfflineExtractionV2Dataset(Dataset):
    def __init__(self, samples: list, num_frames: int = 6, pad_ratio: float = 0.25):
        self.samples = samples
        self.num_frames = num_frames
        self.pad_ratio = pad_ratio

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        info = self.samples[idx]
        sample_id = info["sample_id"]
        try:
            skel_frames, joints_2d, valid_subj, _ = parse_skeleton_2d_and_filter_bodies(
                info["skeleton_path"], max_subjects=2
            )
            anchor_indices = get_temporal_anchors(skel_frames, self.num_frames)
            frames_rgb, clamped_indices = decode_video_frames_sequential(info["rgb_path"], anchor_indices)
            if frames_rgb is None:
                return {"ok": False, "sample_id": sample_id, "reason": "video_decode_failed"}

            # Map joints at clamped indices (in case skeleton length slightly exceeded video length)
            safe_skel_idx = [min(fi, skel_frames - 1) for fi in clamped_indices]
            joints_t = joints_2d[safe_skel_idx]        # (T, 2, 25, 2)
            valid_t = valid_subj[safe_skel_idx]        # (T, 2)

            x1, y1, side, used_fallback = compute_clip_union_square_crop(
                joints_t, img_w=1920, img_h=1080, pad_ratio=self.pad_ratio
            )

            # Project 2D joints to crop-normalized [0, 1] coordinates
            anchors_crop = np.zeros_like(joints_t, dtype=np.float32)
            anchors_crop[..., 0] = (joints_t[..., 0] - x1) / side
            anchors_crop[..., 1] = (joints_t[..., 1] - y1) / side

            # Clean per-subject NaNs: fill occluded single joint with subject frame centroid (or 0.5),
            # and strictly zero out absent subjects (valid_t == False)
            for t in range(self.num_frames):
                for s in range(2):
                    if not valid_t[t, s]:
                        anchors_crop[t, s] = 0.0
                    else:
                        pts = anchors_crop[t, s]  # (25, 2)
                        fin = np.isfinite(pts).all(axis=-1)
                        if fin.any():
                            clipped = np.clip(pts[fin], 0.0, 1.0)
                            centroid = clipped.mean(axis=0)
                            pts[~fin] = centroid
                            anchors_crop[t, s] = np.clip(pts, 0.0, 1.0)
                        else:
                            anchors_crop[t, s] = 0.5

            crops = [crop_square_with_pad(fr, x1, y1, side) for fr in frames_rgb]
            rgb_siglip = torch.stack([resize_and_normalize_pil(c, 384, SIGLIP_MEAN, SIGLIP_STD) for c in crops])
            rgb_dinov2 = torch.stack([resize_and_normalize_pil(c, 336, DINOV2_MEAN, DINOV2_STD) for c in crops])

            return {
                "ok": True,
                "sample_id": sample_id,
                "rgb_siglip": rgb_siglip,                                                  # (T, 3, 384, 384)
                "rgb_dinov2": rgb_dinov2,                                                  # (T, 3, 336, 336)
                "anchors_2d": torch.from_numpy(anchors_crop).to(torch.float16),            # (T, 2, 25, 2)
                "valid_subjects": torch.from_numpy(valid_t),                               # (T, 2) bool
                "crop_box": torch.tensor([x1, y1, side, float(used_fallback)], dtype=torch.float32),
                "frame_indices": torch.tensor(clamped_indices, dtype=torch.int32),         # (T,)
            }
        except Exception as e:
            return {"ok": False, "sample_id": sample_id, "reason": str(e)}


def collate_v2(batch):
    valid = [b for b in batch if b.get("ok", False)]
    failed = [b for b in batch if not b.get("ok", False)]
    if not valid:
        return {"valid": None, "failed": failed}
    out = {}
    for k in valid[0].keys():
        if k == "ok":
            continue
        vals = [b[k] for b in valid]
        if isinstance(vals[0], torch.Tensor):
            out[k] = torch.stack(vals, dim=0)
        else:
            out[k] = vals
    return {"valid": out, "failed": failed}


def pool_grid_2d(tokens_24x24: torch.Tensor, grid_size: int = 6) -> torch.Tensor:
    # (N, 576, D) -> (N, G*G, D)
    N, P, D = tokens_24x24.shape
    side = int(math.isqrt(P))
    x = tokens_24x24.transpose(1, 2).reshape(N, D, side, side)
    x = F.adaptive_avg_pool2d(x, (grid_size, grid_size))
    return x.flatten(2).transpose(1, 2).contiguous()


def sample_native_24x24_key_joints(tokens_24x24: torch.Tensor, anchors_2d: torch.Tensor,
                                   valid_subjects: torch.Tensor) -> torch.Tensor:
    """
    Bilinearly samples native 24x24 patch feature maps at KEY_JOINT_INDICES [Spine, Head, LHand, RHand]
    for both subjects (S=2). Zeroes out absent subjects strictly using valid_subjects mask.
    Inputs:
      tokens_24x24:   (B, T, 576, D)
      anchors_2d:     (B, T, 2, 25, 2) in [0, 1]
      valid_subjects: (B, T, 2) bool
    Returns:
      joint_tokens:   (B, T, 2, K, D) in bfloat16
    """
    B, T, P, D = tokens_24x24.shape
    side = int(math.isqrt(P))  # 24
    K = len(KEY_JOINT_INDICES)

    feat_map = tokens_24x24.view(B * T, side, side, D).permute(0, 3, 1, 2).float()  # (B*T, D, 24, 24)
    # Extract (B, T, 2, K, 2) -> (B*T, 2, K, 2) in [-1, 1]
    coords = anchors_2d[:, :, :, KEY_JOINT_INDICES, :].reshape(B * T, 2, K, 2).float()
    coords = coords * 2.0 - 1.0

    # grid_sample expects (N, C, H_in, W_in) and grid (N, H_out, W_out, 2) -> (N, C, H_out, W_out)
    sampled = F.grid_sample(feat_map, coords, mode="bilinear", padding_mode="border", align_corners=False)
    # (B*T, D, 2, K) -> (B, T, 2, K, D)
    sampled = sampled.permute(0, 2, 3, 1).view(B, T, 2, K, D)

    # Strictly mask out absent subjects so they are clean zeros
    mask = valid_subjects.to(sampled.device).unsqueeze(-1).unsqueeze(-1).float()  # (B, T, 2, 1, 1)
    sampled = sampled * mask
    return sampled.to(torch.bfloat16)


def load_frozen_backbones(device: torch.device):
    logger.info("[*] Loading frozen SigLIP-Large-384 and DINOv2-ViT-L/14 from local caches...")
    try:
        siglip = SiglipVisionModel.from_pretrained("google/siglip-large-patch16-384", local_files_only=True)
    except Exception:
        logger.warning("[!] local_files_only failed for SigLIP; retrying with default HF lookup...")
        siglip = SiglipVisionModel.from_pretrained("google/siglip-large-patch16-384")
    siglip = siglip.to(device).eval()

    local_dinov2_repo = os.path.join(os.environ["TORCH_HOME"], "hub", "facebookresearch_dinov2_main")
    if os.path.isdir(local_dinov2_repo):
        dinov2 = torch.hub.load(local_dinov2_repo, "dinov2_vitl14", source="local")
    else:
        dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
    dinov2 = dinov2.to(device).eval()

    for p in siglip.parameters():
        p.requires_grad = False
    for p in dinov2.parameters():
        p.requires_grad = False

    return siglip, dinov2


def run_verify_only(output_dir: str):
    """
    Audits all generated v2 shards for completeness, integrity, NaNs/Infs, duplicates,
    anchor bounds, feature separation, and writes unified extraction_manifest_v2.json.
    """
    import glob

    shard_files = sorted(glob.glob(os.path.join(output_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        raise FileNotFoundError(f"No ntu_v2_shard_*.pt files found in {output_dir}")

    logger.info(f"[*] Auditing {len(shard_files)} shards in {output_dir}...")
    seen_ids = set()
    dup_ids = []
    total_samples = 0
    total_bytes = 0
    nan_issues = 0
    fallback_count = 0
    action_counts = defaultdict(int)
    sample_sems = []
    sample_joints = []

    expected_keys = {
        "sample_ids", "siglip_grid", "dinov2_grid", "siglip_joints", "dinov2_joints",
        "siglip_global", "dinov2_cls", "anchors_2d", "valid_subjects", "crop_boxes", "frame_indices",
    }

    for sf in shard_files:
        total_bytes += os.path.getsize(sf)
        data = torch.load(sf, map_location="cpu", weights_only=True)
        missing = expected_keys - set(data.keys())
        if missing:
            raise KeyError(f"Shard {sf} missing keys: {missing}")

        ids = data["sample_ids"]
        n = len(ids)
        total_samples += n

        for sid in ids:
            if sid in seen_ids:
                dup_ids.append(sid)
            else:
                seen_ids.add(sid)
            act = parse_action_id(sid)
            if act >= 0:
                action_counts[act] += 1

        # Integrity checks across all tensors
        for tk in ["siglip_grid", "dinov2_grid", "siglip_joints", "dinov2_joints",
                   "siglip_global", "dinov2_cls", "anchors_2d", "crop_boxes"]:
            t = data[tk]
            if t.shape[0] != n:
                raise ValueError(f"Row mismatch in {sf} key {tk}: {t.shape[0]} vs {n}")
            if torch.isnan(t).any() or torch.isinf(t).any():
                nan_issues += 1
                logger.error(f"[!] NaN/Inf detected in {sf} -> {tk}")

        anc = data["anchors_2d"]
        if anc.min().item() < -1e-3 or anc.max().item() > 1.0 + 1e-3:
            logger.error(f"[!] Anchor bounds violation in {sf}: [{anc.min().item()}, {anc.max().item()}]")

        fallback_count += int((data["crop_boxes"][:, 3] > 0.5).sum().item())

        # Collect small sample from first shard for cosine-spread sanity check
        if len(sample_sems) < 500:
            take = min(500 - len(sample_sems), n)
            sample_sems.append(data["siglip_global"][:take].float().mean(dim=1))
            # Primary subject mean over key joints & T
            sample_joints.append(
                torch.cat([
                    F.normalize(data["siglip_joints"][:take, :, 0, :, :].float().mean(dim=(1, 2)), dim=-1),
                    F.normalize(data["dinov2_joints"][:take, :, 0, :, :].float().mean(dim=(1, 2)), dim=-1),
                ], dim=-1)
            )

        del data
        gc.collect()

    # Merge per-shard failure manifests if present
    failed_all = []
    for mf in sorted(glob.glob(os.path.join(output_dir, "meta_shard_*.json"))):
        with open(mf, "r") as f:
            meta = json.load(f)
            failed_all.extend(meta.get("failed_samples", []))

    sems = F.normalize(torch.cat(sample_sems, dim=0), dim=-1)
    sim_s = sems @ sems.T
    off_s = sim_s[~torch.eye(sems.shape[0], dtype=torch.bool)]

    jts = F.normalize(torch.cat(sample_joints, dim=0), dim=-1)
    sim_j = jts @ jts.T
    off_j = sim_j[~torch.eye(jts.shape[0], dtype=torch.bool)]

    manifest = {
        "schema_version": "v2_s2_balanced_plus",
        "num_shards": len(shard_files),
        "total_samples": total_samples,
        "unique_samples": len(seen_ids),
        "duplicate_count": len(dup_ids),
        "nan_or_inf_tensors": nan_issues,
        "num_classes_covered": len(action_counts),
        "fallback_crop_count": fallback_count,
        "fallback_crop_pct": float(fallback_count / max(1, total_samples) * 100.0),
        "total_size_gb": float(total_bytes / (1024 ** 3)),
        "sample500_siglip_global_cos_mean": float(off_s.mean().item()),
        "sample500_siglip_global_cos_std": float(off_s.std().item()),
        "sample500_keyjoints_cos_mean": float(off_j.mean().item()),
        "sample500_keyjoints_cos_std": float(off_j.std().item()),
        "total_failed_skipped": len(failed_all),
        "failed_examples": failed_all[:50],
    }

    manifest_path = os.path.join(output_dir, "extraction_manifest_v2.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 80)
    print(" OFFLINE FEATURES V2 AUDIT SUMMARY (S2-Balanced+)")
    print("=" * 80)
    for k, v in manifest.items():
        if k != "failed_examples":
            print(f"  {k:<36}: {v}")
    print("=" * 80 + "\n")

    if dup_ids or nan_issues > 0:
        raise RuntimeError(f"[!] Audit failed: duplicates={len(dup_ids)}, nan_tensors={nan_issues}")
    logger.info(f"[+] Audit PASSED. Manifest written to {manifest_path}")


def main():
    parser = argparse.ArgumentParser(description="PGMT Offline Feature Extraction v2 (S2-Balanced+: T=6, 6x6 + 24x24 Key Joints)")
    parser.add_argument("--data_root", type=str, default="/nashome/nurul/datasets/ntu_rgbd")
    parser.add_argument("--skeleton_dir", type=str, default=None, help="Optional local NVMe skeleton cache dir")
    parser.add_argument("--output_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--num_frames", type=int, default=6)
    parser.add_argument("--grid_size", type=int, default=6)
    parser.add_argument("--pad_ratio", type=float, default=0.25)
    parser.add_argument("--shard_size", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=48)
    parser.add_argument("--num_workers", type=int, default=7)
    parser.add_argument("--prefetch_factor", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--world_size", type=int, default=1, help="Number of parallel GPU workers")
    parser.add_argument("--rank", type=int, default=0, help="This worker's rank in [0, world_size)")
    parser.add_argument("--resume", action="store_true", help="Skip shards whose .pt file already exists")
    parser.add_argument("--verify_only", action="store_true", help="Audit all completed shards and write manifest")
    args = parser.parse_args()

    if args.verify_only:
        run_verify_only(args.output_dir)
        return

    assert 0 <= args.rank < args.world_size, f"Invalid rank={args.rank} for world_size={args.world_size}"

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skeleton_dir = args.skeleton_dir or os.path.join(args.data_root, "skeleton")
    rgb_dir = os.path.join(args.data_root, "rgb")

    if not os.path.isdir(skeleton_dir) or not os.path.isdir(rgb_dir):
        raise FileNotFoundError(f"Missing dataset dirs: skeleton_dir={skeleton_dir}, rgb_dir={rgb_dir}")

    logger.info(
        f"[Rank {args.rank}/{args.world_size}] Starting Extraction v2 (S2-Balanced+: T={args.num_frames}, "
        f"grid={args.grid_size}x{args.grid_size}, key_joints={KEY_JOINT_INDICES}) on {device}"
    )

    all_samples = build_shuffled_dataset_index(skeleton_dir, rgb_dir, seed=args.seed)
    num_shards = math.ceil(len(all_samples) / args.shard_size)
    my_shard_indices = [s for s in range(num_shards) if (s % args.world_size) == args.rank]

    logger.info(
        f"[Rank {args.rank}/{args.world_size}] Total shards: {num_shards} (shard_size={args.shard_size}). "
        f"Assigned {len(my_shard_indices)} shards: {my_shard_indices}"
    )

    siglip, dinov2 = load_frozen_backbones(device)

    job_t0 = time.time()
    for shard_idx in my_shard_indices:
        shard_path = os.path.join(args.output_dir, f"ntu_v2_shard_{shard_idx:03d}.pt")
        meta_path = os.path.join(args.output_dir, f"meta_shard_{shard_idx:03d}.json")

        if args.resume and os.path.exists(shard_path):
            logger.info(f"[Rank {args.rank}] Shard {shard_idx:03d} already exists, skipping (--resume).")
            continue

        start = shard_idx * args.shard_size
        end = min(len(all_samples), start + args.shard_size)
        shard_samples = all_samples[start:end]

        dataset = OfflineExtractionV2Dataset(
            shard_samples, num_frames=args.num_frames, pad_ratio=args.pad_ratio
        )
        loader_kwargs = dict(
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=False,
            collate_fn=collate_v2,
        )
        if args.num_workers > 0:
            loader_kwargs["prefetch_factor"] = args.prefetch_factor
            loader_kwargs["persistent_workers"] = False

        dataloader = DataLoader(dataset, **loader_kwargs)

        shard_t0 = time.time()
        ids_buf = []
        siglip_grid_buf = []
        dinov2_grid_buf = []
        siglip_joints_buf = []
        dinov2_joints_buf = []
        siglip_global_buf = []
        dinov2_cls_buf = []
        anchors_buf = []
        valid_subj_buf = []
        crop_box_buf = []
        frame_idx_buf = []
        failed_buf = []

        pbar = tqdm(
            dataloader,
            desc=f"[R{args.rank}] Shard {shard_idx:03d}/{num_shards - 1:03d}",
            ascii=True,
            mininterval=15.0,
        )

        with torch.inference_mode():
            for batch_pack in pbar:
                if batch_pack["failed"]:
                    failed_buf.extend(batch_pack["failed"])
                batch = batch_pack["valid"]
                if batch is None:
                    continue

                rgb_s = batch["rgb_siglip"].to(device, non_blocking=True)    # (B, T, 3, 384, 384)
                rgb_d = batch["rgb_dinov2"].to(device, non_blocking=True)    # (B, T, 3, 336, 336)
                anc = batch["anchors_2d"].to(device, non_blocking=True)      # (B, T, 2, 25, 2)
                vsubj = batch["valid_subjects"].to(device, non_blocking=True)  # (B, T, 2)
                B, T = rgb_s.shape[:2]

                rs_flat = rgb_s.view(B * T, *rgb_s.shape[2:])
                rd_flat = rgb_d.view(B * T, *rgb_d.shape[2:])

                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    s_out = siglip(rs_flat)
                    s_24 = s_out.last_hidden_state                        # (B*T, 576, 1024)
                    s_glob = s_out.pooler_output.view(B, T, -1)           # (B, T, 1024)

                    d_out = dinov2.forward_features(rd_flat)
                    d_24 = d_out["x_norm_patchtokens"]                    # (B*T, 576, 1024)
                    d_cls = d_out["x_norm_clstoken"].view(B, T, -1)       # (B, T, 1024)

                    # 1) Pool 24x24 -> GxG (6x6) for Stage 2 LLM spatial cross-attention
                    s_grid = pool_grid_2d(s_24, args.grid_size).view(B, T, args.grid_size ** 2, -1)
                    d_grid = pool_grid_2d(d_24, args.grid_size).view(B, T, args.grid_size ** 2, -1)

                    # 2) Sample native 24x24 key-joint visual tokens [Spine, Head, LHand, RHand] x 2 subjects
                    s_jts = sample_native_24x24_key_joints(s_24.view(B, T, 576, -1), anc, vsubj)
                    d_jts = sample_native_24x24_key_joints(d_24.view(B, T, 576, -1), anc, vsubj)

                ids_buf.extend(batch["sample_id"])
                siglip_grid_buf.append(s_grid.to(torch.bfloat16).cpu())
                dinov2_grid_buf.append(d_grid.to(torch.bfloat16).cpu())
                siglip_joints_buf.append(s_jts.to(torch.bfloat16).cpu())
                dinov2_joints_buf.append(d_jts.to(torch.bfloat16).cpu())
                siglip_global_buf.append(s_glob.to(torch.bfloat16).cpu())
                dinov2_cls_buf.append(d_cls.to(torch.bfloat16).cpu())
                anchors_buf.append(batch["anchors_2d"])
                valid_subj_buf.append(batch["valid_subjects"])
                crop_box_buf.append(batch["crop_box"])
                frame_idx_buf.append(batch["frame_indices"])

        # Always flush shard cleanly after loop finishes (zero tail-batch loss!)
        if ids_buf:
            shard_dict = {
                "sample_ids": ids_buf,
                "siglip_grid": torch.cat(siglip_grid_buf, dim=0).contiguous(),
                "dinov2_grid": torch.cat(dinov2_grid_buf, dim=0).contiguous(),
                "siglip_joints": torch.cat(siglip_joints_buf, dim=0).contiguous(),
                "dinov2_joints": torch.cat(dinov2_joints_buf, dim=0).contiguous(),
                "siglip_global": torch.cat(siglip_global_buf, dim=0).contiguous(),
                "dinov2_cls": torch.cat(dinov2_cls_buf, dim=0).contiguous(),
                "anchors_2d": torch.cat(anchors_buf, dim=0).contiguous(),
                "valid_subjects": torch.cat(valid_subj_buf, dim=0).contiguous(),
                "crop_boxes": torch.cat(crop_box_buf, dim=0).contiguous(),
                "frame_indices": torch.cat(frame_idx_buf, dim=0).contiguous(),
            }

            # Atomic save (.tmp -> final) so timeouts can never corrupt a shard
            tmp_path = shard_path + ".tmp"
            torch.save(shard_dict, tmp_path)
            os.replace(tmp_path, shard_path)

            dt = time.time() - shard_t0
            size_gb = os.path.getsize(shard_path) / (1024 ** 3)
            logger.info(
                f"[Rank {args.rank}] Saved shard {shard_idx:03d}: {len(ids_buf)} valid / {len(failed_buf)} failed "
                f"| {size_gb:.2f} GB | {dt:.1f}s ({len(ids_buf) / max(1e-6, dt):.1f} vids/s)"
            )

            meta_dict = {
                "shard_idx": shard_idx,
                "num_valid": len(ids_buf),
                "num_failed": len(failed_buf),
                "failed_samples": failed_buf,
                "elapsed_sec": dt,
            }
            with open(meta_path, "w") as f:
                json.dump(meta_dict, f, indent=2)

            del shard_dict

        del ids_buf, siglip_grid_buf, dinov2_grid_buf, siglip_joints_buf, dinov2_joints_buf
        del siglip_global_buf, dinov2_cls_buf, anchors_buf, valid_subj_buf, crop_box_buf, frame_idx_buf
        del dataset, dataloader
        gc.collect()

    logger.info(
        f"[Rank {args.rank}/{args.world_size}] Completed all assigned shards in {(time.time() - job_t0) / 60.0:.1f} min."
    )


if __name__ == "__main__":
    main()
