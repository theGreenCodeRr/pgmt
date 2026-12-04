import os
import sys
import gc
import glob
import argparse
import logging

os.environ.setdefault("HF_HOME", "/nashome/nurul/PGMT_Code/hf_cache")
os.environ.setdefault("TORCH_HOME", "/nashome/nurul/PGMT_Code/torch_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, SiglipTextModel
from tqdm import tqdm

from dataset_split_v2 import (
    NTURGBD_Phase1V2Dataset,
    SYNSE_NTU120_UNSEEN_10,
    SYNSE_NTU120_UNSEEN_24,
)
from pgmt_split_architecture_v2 import PGMTPhase1V2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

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


def load_model_weights(checkpoint_path: str, window_size_override: int = None, use_ema: bool = False):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    win_size = int(window_size_override or ckpt.get("window_size", 16))
    model = PGMTPhase1V2(vis_dim=1024, grid_tokens=36, window_size=win_size, stage1_pretraining=True)

    state_dict = ckpt.get("model", ckpt.get("model_state_dict", ckpt))
    clean = {}
    for k, v in state_dict.items():
        clean_k = k.replace("_orig_mod.", "", 1).replace("module.", "", 1)
        clean[clean_k] = v
    missing, unexpected = model.load_state_dict(clean, strict=False)
    logger.info(
        f"[*] Loaded {checkpoint_path} (W={win_size}, missing={len(missing)}, unexpected={len(unexpected)})"
    )
    if use_ema and isinstance(ckpt, dict) and "ema_teacher" in ckpt:
        ema_missing, ema_unexp = model.load_state_dict(ckpt["ema_teacher"], strict=False)
        logger.info(
            f"[*] Overlaid EMA teacher backbone weights (missing={len(ema_missing)}, unexpected={len(ema_unexp)})"
        )
    return model, win_size


def _format_prompt(class_idx: int, template_idx: int) -> str:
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


def get_text_embeddings(device, target_indices):
    try:
        tokenizer = AutoTokenizer.from_pretrained("google/siglip-large-patch16-384", local_files_only=True)
        text_model = SiglipTextModel.from_pretrained("google/siglip-large-patch16-384", local_files_only=True).to(device)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("google/siglip-large-patch16-384")
        text_model = SiglipTextModel.from_pretrained("google/siglip-large-patch16-384").to(device)
    text_model.eval()

    with torch.inference_mode():
        p_single = [_format_prompt(i, 0) for i in target_indices]
        inp = tokenizer(p_single, padding="max_length", return_tensors="pt", truncation=True).to(device)
        single = F.normalize(text_model(**inp).pooler_output.float(), dim=-1, eps=1e-8)

        ens = torch.zeros_like(single)
        for t_idx in range(3):
            prompts = [_format_prompt(i, t_idx) for i in target_indices]
            inp = tokenizer(prompts, padding="max_length", return_tensors="pt", truncation=True).to(device)
            ens += F.normalize(text_model(**inp).pooler_output.float(), dim=-1, eps=1e-8)
        ens = F.normalize(ens, dim=-1, eps=1e-8)

    del text_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return single, ens


def main():
    parser = argparse.ArgumentParser(description="PGMT Phase 1 v2 Zero-Shot Evaluation (SynSE 110/10, 96/24, or All-120)")
    parser.add_argument("--split_type", type=str, required=True, choices=["110_10", "96_24", "all_120"])
    parser.add_argument("--protocol", type=str, default="xsub", choices=["all", "xsub", "xset"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--feature_dir", type=str, default="/nashome/nurul/PGMT_Code/offline_features/ntu")
    parser.add_argument("--skeleton_dir", type=str, default="/tmp/skeleton_cache")
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--use_ema", action="store_true", help="Overlay EMA teacher backbone weights if stored in checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.split_type == "110_10":
        target_indices, zsl_count, split_name = list(SYNSE_NTU120_UNSEEN_10), 10, "test"
    elif args.split_type == "96_24":
        target_indices, zsl_count, split_name = list(SYNSE_NTU120_UNSEEN_24), 24, "test"
    else:
        target_indices, zsl_count, split_name = list(range(120)), 0, ("all" if args.protocol == "all" else "test")

    idx_to_local = {g: l for l, g in enumerate(target_indices)}

    model, win_size = load_model_weights(args.checkpoint, args.window_size, use_ema=args.use_ema)
    model = model.to(device).eval()

    text_single, text_ens = get_text_embeddings(device, target_indices)

    shard_files = sorted(glob.glob(os.path.join(args.feature_dir, "ntu_v2_shard_*.pt")))
    if not shard_files:
        logger.error(f"[!] No ntu_v2_shard_*.pt files in {args.feature_dir}")
        sys.exit(1)

    total = 0
    s_top1 = s_top5 = e_top1 = e_top5 = 0

    with torch.inference_mode():
        for sf in shard_files:
            shard_data = torch.load(sf, map_location="cpu", weights_only=True, mmap=True)
            ds = NTURGBD_Phase1V2Dataset(
                shard_data=shard_data, skeleton_dir=args.skeleton_dir,
                protocol=args.protocol, split=split_name, zsl_classes=zsl_count,
                window_size=win_size, skeleton_only=True, augment=False, return_dual_views=False,
            )
            if len(ds) == 0:
                del shard_data, ds
                continue

            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
            for batch in tqdm(loader, desc=os.path.basename(sf), leave=False, ascii=True):
                kin = batch["kinematic_streams"].to(device, non_blocking=True)
                smask = batch["subject_mask"].to(device, non_blocking=True)
                B, T = kin.shape[:2]
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    _, q_sem = model.encode_kinematics(kin, subject_mask=smask)
                    # Match training frame-level normalization before temporal mean-pooling
                    g_sem_t = F.normalize(torch.nan_to_num(q_sem.mean(dim=1).float(), nan=0.0, posinf=0.0, neginf=0.0), p=2, dim=-1, eps=1e-8)

                g_sem = F.normalize(g_sem_t.view(B, T, -1).mean(dim=1), p=2, dim=-1, eps=1e-8)

                logits_s = g_sem @ text_single.T
                logits_e = g_sem @ text_ens.T
                k_val = min(5, logits_s.shape[1])
                top_s = logits_s.topk(k_val, dim=-1).indices.cpu()
                top_e = logits_e.topk(k_val, dim=-1).indices.cpu()

                for j, lbl in enumerate(batch["action_label"].tolist()):
                    if lbl not in idx_to_local:
                        continue
                    loc = idx_to_local[lbl]
                    total += 1
                    if top_s[j, 0].item() == loc:
                        s_top1 += 1
                    if loc in top_s[j].tolist():
                        s_top5 += 1
                    if top_e[j, 0].item() == loc:
                        e_top1 += 1
                    if loc in top_e[j].tolist():
                        e_top5 += 1

            del shard_data, ds
            gc.collect()

    logger.info("=" * 65)
    logger.info(f" PHASE 1 V2 ZERO-SHOT RESULTS ({args.split_type} | {args.protocol.upper()} | N={total})")
    logger.info("=" * 65)
    if total > 0:
        logger.info(f"  Single Prompt -> Top-1: {s_top1 / total * 100:.2f}% | Top-5: {s_top5 / total * 100:.2f}%")
        logger.info(f"  Ensemble (3x) -> Top-1: {e_top1 / total * 100:.2f}% | Top-5: {e_top5 / total * 100:.2f}%")
    logger.info("=" * 65)


if __name__ == "__main__":
    main()
