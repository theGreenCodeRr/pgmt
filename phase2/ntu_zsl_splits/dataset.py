"""
Zero-leakage NTU-60 / NTU-120 ZSL split dataset wrapper subclassing phase1.dataset unchanged.
"""

import logging
from typing import Optional

from phase1.dataset import NTURGBD_Phase1V3Dataset
from phase2.ntu_zsl_splits.splits import (
    NTU60_TRAIN_SUBJECTS,
    NTU120_TRAIN_SUBJECTS,
    get_split_config,
)

logger = logging.getLogger(__name__)


class NTUZSLSplitDataset(NTURGBD_Phase1V3Dataset):
    """
    Subclasses phase1.dataset.NTURGBD_Phase1V3Dataset to support arbitrary verified
    NTU-60 and NTU-120 zero-shot splits without modifying phase1/.

    Leakage guards enforced inside _filter_shard():
      - For ntu60_* splits: strictly requires setup <= 17, subject <= 40, action < 60,
        and uses the official 20 NTU-60 X-Sub training subjects.
      - For split == 'train': strictly excludes all unseen classes and all test subjects.
      - For split == 'test': strictly includes ONLY unseen classes on test subjects.
      - For split == 'val_seen': strictly includes ONLY seen classes on test subjects
        (for leak-free validation probes during training).
    """

    def __init__(
        self,
        shard_data: dict,
        split_name: str,
        split: str = "train",
        skeleton_dir: Optional[str] = None,
        window_size: int = 20,
        max_subjects: int = 2,
        center_skeleton: bool = True,
        filter_ghost_bodies: bool = True,
        skeleton_only: bool = False,
        augment: bool = False,
        return_dual_views: bool = False,
        require_skeleton_dir: bool = True,
    ):
        self.split_name = split_name
        self.split_cfg = get_split_config(split_name)
        self.dataset_subset = self.split_cfg["dataset"]  # "ntu60" or "ntu120"
        self.split_unseen_set = frozenset(self.split_cfg["unseen"])
        self.split_mode_custom = split.lower()
        assert self.split_mode_custom in {"train", "test", "val_seen"}, (
            f"Unsupported split '{split}'. Use 'train', 'test', or 'val_seen'."
        )

        # Allow metadata-only dry-run checks without requiring /tmp/skeleton_cache to exist
        if not require_skeleton_dir and skeleton_dir is None:
            skeleton_dir = "/nashome/nurul/PGMT_Code"

        super().__init__(
            shard_data=shard_data,
            skeleton_dir=skeleton_dir,
            protocol=self.split_cfg["protocol"],
            split="train" if self.split_mode_custom == "train" else "test",
            zsl_classes=0,
            window_size=window_size,
            max_subjects=max_subjects,
            center_skeleton=center_skeleton,
            filter_ghost_bodies=filter_ghost_bodies,
            skeleton_only=skeleton_only,
            augment=augment,
            return_dual_views=return_dual_views,
        )

    def _filter_shard(self):
        train_subjects = NTU60_TRAIN_SUBJECTS if self.dataset_subset == "ntu60" else NTU120_TRAIN_SUBJECTS
        max_action = 60 if self.dataset_subset == "ntu60" else 120
        unseen_set = self.split_unseen_set

        valid_indices, valid_ids, valid_actions = [], [], []
        for row_idx, sid in enumerate(self.shard_data["sample_ids"]):
            meta = self._parse_filename(sid)
            if meta is None:
                continue

            # Strict dataset boundary guard (zero NTU-120 leakage into NTU-60)
            if self.dataset_subset == "ntu60":
                if meta["setup"] > 17 or meta["subject"] > 40 or meta["action"] >= 60:
                    continue
            else:
                if meta["action"] >= 120:
                    continue

            is_train_subj = meta["subject"] in train_subjects
            is_unseen_cls = meta["action"] in unseen_set

            if self.split_mode_custom == "train":
                if not is_train_subj or is_unseen_cls:
                    continue
            elif self.split_mode_custom == "test":
                if is_train_subj or not is_unseen_cls:
                    continue
            elif self.split_mode_custom == "val_seen":
                if is_train_subj or is_unseen_cls:
                    continue

            # Runtime zero-leakage assertions
            assert 0 <= meta["action"] < max_action, f"Action out of range: {sid}"
            if self.dataset_subset == "ntu60":
                assert meta["setup"] <= 17 and meta["subject"] <= 40, f"NTU-120 leak into NTU-60: {sid}"
            if self.split_mode_custom == "train":
                assert not is_unseen_cls, f"Unseen class leaked into train set: {sid}"
                assert is_train_subj, f"Test subject leaked into train set: {sid}"
            elif self.split_mode_custom == "test":
                assert is_unseen_cls, f"Seen class leaked into unseen test set: {sid}"
                assert not is_train_subj, f"Train subject leaked into test set: {sid}"

            valid_indices.append(row_idx)
            valid_ids.append(sid)
            valid_actions.append(meta["action"])

        return valid_indices, valid_ids, valid_actions
