"""
Canonical 0-indexed unseen action class definitions for extended NTU-60 and NTU-120
zero-shot DS-GTA splits (NTU filename A### -> int(###) - 1).
"""

from typing import Dict, Any

# Official NTU RGB+D 60 Cross-Subject (X-Sub) train subject IDs (20 of 40 subjects)
NTU60_TRAIN_SUBJECTS = frozenset({
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35, 38,
})

# Official NTU RGB+D 120 Cross-Subject (X-Sub) train subject IDs (53 of 106 subjects)
NTU120_TRAIN_SUBJECTS = frozenset({
    1, 2, 4, 5, 8, 9, 13, 14, 15, 16, 17, 18, 19, 25, 27, 28, 31, 34, 35,
    38, 45, 46, 47, 49, 50, 52, 53, 54, 55, 56, 57, 58, 59, 70, 74, 78,
    80, 81, 82, 83, 84, 85, 86, 89, 91, 92, 93, 94, 95, 97, 98, 100, 103,
})

ZSL_SPLITS: Dict[str, Dict[str, Any]] = {
    # Verified SynSE / SMIE / PURLS / SCoPLe / TDSM / SkeletonLLM NTU-60 splits (0-indexed):
    "ntu60_55_5": {
        "dataset": "ntu60",
        "protocol": "xsub",
        "num_classes": 60,
        "unseen": (10, 11, 19, 26, 56),
        "verified": True,
    },
    "ntu60_48_12": {
        "dataset": "ntu60",
        "protocol": "xsub",
        "num_classes": 60,
        "unseen": (3, 5, 9, 12, 15, 40, 42, 47, 51, 56, 58, 59),
        "verified": True,
    },
    # Verified official azzh1/PURLS splits (ru20, ru30, ru40, ru60; 0-indexed):
    "ntu60_40_20": {
        "dataset": "ntu60",
        "protocol": "xsub",
        "num_classes": 60,
        "unseen": (0, 12, 13, 14, 15, 16, 17, 22, 23, 26, 29, 30, 31, 35, 36, 42, 43, 48, 56, 57),
        "verified": True,
    },
    "ntu60_30_30": {
        "dataset": "ntu60",
        "protocol": "xsub",
        "num_classes": 60,
        "unseen": (
            0, 1, 2, 6, 7, 8, 10, 12, 13, 15, 16, 18, 20, 21, 25,
            26, 27, 31, 32, 33, 39, 42, 45, 47, 48, 51, 52, 55, 58, 59,
        ),
        "verified": True,
    },
    "ntu120_80_40": {
        "dataset": "ntu120",
        "protocol": "xsub",
        "num_classes": 120,
        "unseen": (
            11, 12, 18, 22, 23, 26, 28, 34, 37, 38, 42, 44, 46, 47, 48, 57, 59, 64, 66, 70,
            73, 74, 75, 83, 86, 90, 92, 93, 95, 96, 102, 104, 107, 108, 110, 112, 115, 116, 118, 119,
        ),
        "verified": True,
    },
    "ntu120_60_60": {
        "dataset": "ntu120",
        "protocol": "xsub",
        "num_classes": 120,
        "unseen": (
            0, 1, 4, 6, 7, 8, 9, 17, 18, 21, 23, 25, 26, 28, 30, 32, 33, 34, 37, 38,
            39, 40, 41, 42, 44, 45, 50, 51, 52, 53, 56, 61, 62, 65, 67, 68, 69, 70, 74, 77,
            78, 81, 83, 87, 89, 90, 91, 92, 94, 95, 96, 97, 100, 101, 109, 111, 114, 115, 116, 118,
        ),
        "verified": True,
    },
}


def get_split_config(split_name: str) -> Dict[str, Any]:
    if split_name not in ZSL_SPLITS:
        raise ValueError(f"Unknown split_name '{split_name}'. Valid keys: {sorted(ZSL_SPLITS.keys())}")
    cfg = ZSL_SPLITS[split_name]
    if not cfg.get("verified") or cfg.get("unseen") is None:
        raise ValueError(
            f"Split '{split_name}' is a placeholder whose unseen class IDs have not been verified yet."
        )
    unseen = tuple(cfg["unseen"])
    num_classes = int(cfg["num_classes"])
    assert len(set(unseen)) == len(unseen), f"Duplicate class IDs in {split_name}: {unseen}"
    assert all(0 <= c < num_classes for c in unseen), f"Out-of-range class IDs in {split_name}: {unseen}"
    return cfg
