"""
Shared constants, prompt utilities, and inference loading helpers for Phase 1 (DS-GTA).

Self-contained module with zero external dependencies on archived/obsolete code.
"""

import os
from typing import Sequence, Tuple

import torch
import torch.nn.functional as F

from phase1.dataset import SYNSE_NTU120_UNSEEN_10, SYNSE_NTU120_UNSEEN_24

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FEATURE_DIR = os.path.join(REPO_ROOT, "offline_features", "ntu")
DEFAULT_CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints", "phase1", "ds_gta")
DEFAULT_ARTIFACTS_DIR = os.path.join(REPO_ROOT, "eval_artifacts", "phase1_ds_gta")
DEFAULT_LOG_DIR = os.path.join(REPO_ROOT, "logs", "phase1", "ds_gta")
DEFAULT_HF_CACHE = os.path.join(REPO_ROOT, "hf_cache")
DEFAULT_TORCH_CACHE = os.path.join(REPO_ROOT, "torch_cache")
DEFAULT_MPL_CACHE = os.path.join(REPO_ROOT, "matplotlib_cache")

NTU120_CLASSES = [
    "drink water", "eat meal or snack", "brushing teeth", "brushing hair", "drop",
    "pickup", "throw", "sitting down", "standing up", "clapping",
    "reading", "writing", "tear up paper", "wear jacket", "take off jacket",
    "wear a shoe", "take off a shoe", "wear on glasses", "take off glasses", "put on a hat or cap",
    "take off a hat or cap", "cheer up", "hand waving", "kicking something", "reach into pocket",
    "hopping", "jump up", "make a phone call", "playing with phone or tablet", "typing on a keyboard",
    "pointing to something with finger", "taking a selfie", "check time", "rub two hands together", "nod head or bow",
    "shake head", "wipe face", "salute", "put the palms together", "cross hands in front",
    "sneeze or cough", "staggering", "falling", "touch head", "touch chest",
    "touch back", "touch neck", "nausea or vomiting condition", "use a fan", "punching or slapping other person",
    "kicking other person", "pushing other person", "pat on back of other person", "point finger at the other person", "hugging other person",
    "giving something to other person", "touch other person's pocket", "handshaking", "walking towards each other", "walking apart from each other",
    "put on headphone", "take off headphone", "shoot at the basket", "bounce ball", "tennis bat swing",
    "juggling table tennis balls", "hush", "flick hair", "thumb up", "thumb down",
    "make ok sign", "make victory sign", "staple", "counting money", "cutting nails",
    "cutting paper", "snapping fingers", "open bottle", "sniff", "squat down",
    "toss a coin", "fold paper", "ball up paper", "play magic cube", "apply cream on face",
    "apply cream on hand back", "put on bag", "take off bag", "put something into a bag", "take something out of a bag",
    "open a box", "move heavy objects", "shake fist", "throw up cap or hat", "hands up",
    "cross arms", "arm circles", "arm swings", "running on the spot", "butt kicks",
    "cross toe touch", "side kick", "yawn", "stretch oneself", "blow nose",
    "hit other person with something", "wield knife towards other person", "knock over other person", "grab other person's stuff", "shoot at other person with a gun",
    "step on foot", "high-five", "cheers and drink", "carry something with other person", "take a photo of other person",
    "follow other person", "whisper in other person's ear", "exchange things with other person", "support somebody with hand", "rock-paper-scissors",
]

# Reciprocal 2-person actions whose NTU label phrase takes a plural subject ("two people ...")
# 57: handshaking (A58), 58: walking towards each other (A59), 59: walking apart from each other (A60),
# 111: high-five (A112), 112: cheers and drink (A113), 119: rock-paper-scissors (A120)
RECIPROCAL_TWO_PERSON_INDICES = {57, 58, 59, 111, 112, 119}


def format_ntu_prompt(class_idx: int, template_idx: int) -> str:
    cls_name = NTU120_CLASSES[class_idx]
    if class_idx in RECIPROCAL_TWO_PERSON_INDICES:
        templates = (
            "A video of two people {}.",
            "A photo of two people {}.",
            "Two people {}.",
        )
    else:
        templates = (
            "A video of a person {}.",
            "A photo of a person {}.",
            "A person {}.",
        )
    return templates[template_idx].format(cls_name)


def get_text_embeddings(device: torch.device, target_indices: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode NTU-120 action prompts with frozen SigLIP-L-384 (single prompt & 3x ensemble)."""
    os.environ.setdefault("HF_HOME", DEFAULT_HF_CACHE)
    os.environ.setdefault("TORCH_HOME", DEFAULT_TORCH_CACHE)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    from transformers import AutoTokenizer, SiglipTextModel

    try:
        tokenizer = AutoTokenizer.from_pretrained("google/siglip-large-patch16-384", local_files_only=True)
        text_model = SiglipTextModel.from_pretrained("google/siglip-large-patch16-384", local_files_only=True).to(device)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("google/siglip-large-patch16-384")
        text_model = SiglipTextModel.from_pretrained("google/siglip-large-patch16-384").to(device)
    text_model.eval()

    with torch.inference_mode():
        p_single = [format_ntu_prompt(i, 0) for i in target_indices]
        inp = tokenizer(p_single, padding="max_length", return_tensors="pt", truncation=True).to(device)
        single = F.normalize(text_model(**inp).pooler_output.float(), dim=-1, eps=1e-8)

        ens = torch.zeros_like(single)
        for t_idx in range(3):
            prompts = [format_ntu_prompt(i, t_idx) for i in target_indices]
            inp = tokenizer(prompts, padding="max_length", return_tensors="pt", truncation=True).to(device)
            ens += F.normalize(text_model(**inp).pooler_output.float(), dim=-1, eps=1e-8)
        ens = F.normalize(ens, dim=-1, eps=1e-8)

    del text_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return single, ens


__all__ = [
    "REPO_ROOT",
    "DEFAULT_FEATURE_DIR",
    "DEFAULT_CKPT_DIR",
    "DEFAULT_ARTIFACTS_DIR",
    "DEFAULT_LOG_DIR",
    "DEFAULT_HF_CACHE",
    "DEFAULT_TORCH_CACHE",
    "DEFAULT_MPL_CACHE",
    "NTU120_CLASSES",
    "RECIPROCAL_TWO_PERSON_INDICES",
    "SYNSE_NTU120_UNSEEN_10",
    "SYNSE_NTU120_UNSEEN_24",
    "format_ntu_prompt",
    "get_text_embeddings",
]
