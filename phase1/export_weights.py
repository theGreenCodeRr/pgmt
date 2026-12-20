#!/usr/bin/env python3
"""
Phase 1 (DS-GTA) Inference Weight Exporter, Model Card Generator, & Hugging Face Hub Sync.

Features:
  1. Loads the 6 locked EMA checkpoints from checkpoints/phase1/ds_gta/ and strips
     optimizer states, online student weights, and all 10.55M discarded pretraining
     auxiliaries — saving strictly the 28.47M (28,471,838-param) skeleton-only
     inference state dict (FP32 default, optional --bf16) + minimal metadata into
     exports/phase1_hf/.
  2. Copies cached siglip_ntu120_text_emb.pt into exports/phase1_hf/.
  3. Verifies EVERY exported .pth by loading it into DSGTAInferenceModel with
     strict=True and asserting exact 28,471,838 parameter count.
  4. Generates a publication-ready Hugging Face Model Card (exports/phase1_hf/README.md).
  5. Optional --push_to_hub --repo_id <USER>/<REPO> [--private]: uploads
     exports/phase1_hf/ via huggingface_hub.HfApi and automatically syncs live
     HF URLs into KB/EXTERNAL_LINKS.md, README.md, and phase1/README.md.
"""

import argparse
import os
import re
import shutil
import sys
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from phase1.architecture import DSGTAInferenceModel, INFERENCE_MODULE_PREFIXES
from phase1.common import DEFAULT_CKPT_DIR, REPO_ROOT

EXPECTED_INFERENCE_PARAMS = 28_471_838

# (output_filename, source_rel_path, split_label, benchmark_summary)
EXPORT_SPECS: List[Tuple[str, str, str, str]] = [
    (
        "ds_gta_xsub.pth",
        "xsub_zsl0/epoch_100.pth",
        "xsub_zsl0",
        "X-Sub Linear Probe (79.81% BN6144) & Strict Inductive Retrieval (63.72% / 63.99%)",
    ),
    (
        "ds_gta_xsub_zsl120.pth",
        "xsub_zsl0/best_val.pth",
        "xsub_zsl0",
        "120-Way Open-Vocab ZSL (25.41% Top-1 / 60.42% Top-5) & RTX 4070 Latency (145.0 Hz)",
    ),
    (
        "ds_gta_xset.pth",
        "xset_zsl0/epoch_100.pth",
        "xset_zsl0",
        "X-Set Linear Probe (81.29% BN6144)",
    ),
    (
        "ds_gta_synse110_10.pth",
        "xsub_zsl10/epoch_100.pth",
        "xsub_zsl10",
        "Official SynSE 110/10 ZSL (68.47% Top-1 / 96.17% Top-5)",
    ),
    (
        "ds_gta_synse96_24.pth",
        "xsub_zsl24/epoch_100.pth",
        "xsub_zsl24",
        "Official SynSE 96/24 ZSL (43.80% Top-1 / 77.87% Top-5)",
    ),
    (
        "ds_gta_full_corpus.pth",
        "all_zsl0/latest.pth",
        "all_zsl0",
        "Full-Corpus Capacity Retrieval (97.33% Fused / 96.20% Geo)",
    ),
]


def _clean_key(k: str) -> str:
    if k.startswith("_orig_mod."):
        k = k[len("_orig_mod."):]
    if k.startswith("module."):
        k = k[len("module."):]
    return k


def extract_ema_inference_state_dict(ckpt: dict, use_bf16: bool = False) -> Dict[str, torch.Tensor]:
    """Extract ONLY the 5 EMA inference submodules (28,471,838 params)."""
    if "ema_teacher" not in ckpt or not isinstance(ckpt["ema_teacher"], dict):
        raise KeyError("Checkpoint does not contain 'ema_teacher' state dict.")

    raw_ema = ckpt["ema_teacher"]
    inf_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_ema.items():
        ck = _clean_key(k)
        if ck.startswith(INFERENCE_MODULE_PREFIXES):
            t = v.detach().cpu()
            if torch.is_floating_point(t):
                t = t.to(torch.bfloat16 if use_bf16 else torch.float32)
            inf_sd[ck] = t.contiguous()
    return inf_sd


def verify_exported_checkpoint(export_path: str, run_forward_check: bool = False) -> Tuple[int, float]:
    """Load exported .pth strictly into DSGTAInferenceModel and assert exact param count."""
    payload = torch.load(export_path, map_location="cpu", weights_only=False)
    state_dict = payload["state_dict"]
    win = int(payload.get("window_size", 20))

    model = DSGTAInferenceModel(window_size=win)
    model.load_state_dict(state_dict, strict=True)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == EXPECTED_INFERENCE_PARAMS, (
        f"Expected {EXPECTED_INFERENCE_PARAMS:,} inference params, got {n_params:,}"
    )

    if run_forward_check:
        model.eval()
        with torch.inference_mode():
            dummy_kin = torch.zeros(1, 6, 4, win, 2, 25, 3, dtype=torch.float32)
            dummy_mask = torch.ones(1, 6, win, 2, dtype=torch.bool)
            out = model(dummy_kin, subject_mask=dummy_mask)
            assert tuple(out["tokens"].shape) == (1, 6, 4, 1024), f"Unexpected tokens shape: {out['tokens'].shape}"
            assert tuple(out["z_geo"].shape) == (1, 1024)
            assert tuple(out["z_sem"].shape) == (1, 1024)

    size_mb = os.path.getsize(export_path) / (1024.0 * 1024.0)
    return n_params, size_mb


def build_hf_model_card(exported_records: List[dict], dtype_str: str) -> str:
    rows = []
    for rec in exported_records:
        rows.append(
            f"| `{rec['filename']}` | `{rec['split']}` (Ep {rec['epoch']} EMA) | "
            f"{rec['size_mb']:.1f} MB | {rec['summary']} |"
        )
    table_md = "\n".join(rows)

    return f"""---
license: other
tags:
  - skeleton-action-recognition
  - zero-shot-learning
  - self-supervised-learning
  - embodied-ai
  - hypergraph-transformer
  - pytorch
datasets:
  - ntu-rgbd-120
---

# DS-GTA: Dual-Stream Graph Token Alignment (Phase 1 — PGMT)

**Render-Free, Label-Free 3D Skeleton Representation & Open-Vocabulary Grounding (`28.47M` Inference Parameters)**

- **Author:** MD Nurul Islam (Graduate School of Software and Information Science, Iwate Prefectural University)
- **Code Repository:** https://github.com/theGreenCodeRr/pgmt
- **Paper:** *Render-Free Kinematic Grounding: Label-Free Dual-Stream Alignment for Zero-Shot and Self-Supervised Skeleton Representation* (AROB 2027)

## Overview

`DS-GTA` aligns a compact **28.47M-parameter** 4-channel factorized spatio-temporal hypergraph encoder (`MS-HyperTR-ST`) offline to frozen `DINOv2-ViT-L/14` (`304.37M`) and `SigLIP-L-384` vision (`316.28M`) encoders with **zero action labels**. At inference, all RGB inputs, frozen encoders, and auxiliary pretraining modules (`10.55M`) are discarded — running **100% skeleton-only, render-free** to emit **24 part-grounded tokens** `(B, 6, 4, 1024)` plus decoupled `Geo` and `Sem` embeddings at **`145.0 Hz` (`6.90 ms`, `183.2 MB` VRAM, `85.64 GFLOPs`)** on a consumer RTX 4070.

## Locked NTU RGB+D 120 Benchmarks (Zero Pretraining Action Labels)

| Benchmark | Split / Protocol | DS-GTA (Ours) | Key Reference |
| :--- | :--- | :---: | :--- |
| **Frozen Linear Probe** | X-Sub / X-Set (`BN6144`) | **`79.81%` / `81.29%`** | SKEYES `79.1% / 80.1%`, MAMP `78.6% / 79.1%` |
| **Official SynSE ZSL** | `110/10` / `96/24` (`Ens14x` Cal.) | **`68.47%` / `43.80%`** | InternVL3-8B `67.03%` (`110/10`), SynSE `62.69% / 38.70%` |
| **120-Way Open-Vocab ZSL** | X-Sub (`N=51,108`, Cal.) | **`25.41%` T1 / `60.42%` T5** | Frozen RGB SigLIP-L (`316.28M`): `23.18% / 53.95%` |
| **Strict Inductive Retrieval** | X-Sub (`N=51,108`, Geo QB-Norm) | **`63.72%` S→R / `63.99%` R→S** | Top-10: `90.89%` S→R / `92.23%` R→S |
| **Consumer GPU Efficiency** | RTX 4070 (`B=1`, BF16) | **`6.90 ms` (`145.0 Hz`, `0.18 GB`)** | SkeletonLLM (RTX 4090): `191.6 ms` (`5.2 Hz`, `15.5 GB`) |

## Exported Inference Checkpoints (`{dtype_str}`, EMA, `28,471,838` Params)

| File | Source Split & Epoch | Size | Primary Benchmark |
| :--- | :--- | :---: | :--- |
{table_md}
| `siglip_ntu120_text_emb.pt` | Offline Cached Prototypes | — | Frozen `SigLIP-L-384` NTU-120 Text Prototypes |

## Quick Usage

```python
import torch
from phase1.architecture import DSGTAInferenceModel

ckpt = torch.load("ds_gta_xsub.pth", map_location="cpu", weights_only=False)
model = DSGTAInferenceModel(window_size=ckpt["window_size"]).eval()
model.load_state_dict(ckpt["state_dict"], strict=True)

# Input: 4-channel kinematic tensor (B, T=6, C_streams=4, W=20, M=2, V=25, 3)
kin = torch.zeros(1, 6, 4, 20, 2, 25, 3)
mask = torch.ones(1, 6, 20, 2, dtype=torch.bool)
with torch.inference_mode():
    out = model(kin, subject_mask=mask)
# out["tokens"]: (1, 6, 4, 1024), out["z_geo"]: (1, 1024), out["z_sem"]: (1, 1024)
```
"""


def _build_links_block(repo_id: str, exported_records: List[dict]) -> str:
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    lines = [
        "| Exported File | Source Split / Epoch | Primary Benchmark | Hugging Face URL |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for rec in exported_records:
        fn = rec["filename"]
        url = f"{base_url}/{fn}"
        lines.append(
            f"| `{fn}` | `{rec['split']}` (Ep {rec['epoch']} EMA) | {rec['summary']} | [{fn}]({url}) |"
        )
    emb_url = f"{base_url}/siglip_ntu120_text_emb.pt"
    lines.append(
        f"| `siglip_ntu120_text_emb.pt` | Offline Cached Prototypes | Frozen `SigLIP-L-384` NTU-120 Text Prototypes | [siglip_ntu120_text_emb.pt]({emb_url}) |"
    )
    return "\n".join(lines)


def sync_markdown_links(repo_id: str, exported_records: List[dict]) -> None:
    """Update HF Hub URLs between marker tags in KB/EXTERNAL_LINKS.md, README.md, and phase1/README.md."""
    repo_url = f"https://huggingface.co/{repo_id}"
    links_table = _build_links_block(repo_id, exported_records)

    targets = [
        os.path.join(REPO_ROOT, "KB", "EXTERNAL_LINKS.md"),
        os.path.join(REPO_ROOT, "README.md"),
        os.path.join(REPO_ROOT, "phase1", "README.md"),
    ]
    for path in targets:
        if not os.path.exists(path):
            continue
        txt = open(path, "r", encoding="utf-8").read()
        updated = re.sub(
            r"<!-- HF_REPO_START -->.*?<!-- HF_REPO_END -->",
            f"<!-- HF_REPO_START -->[{repo_id}]({repo_url})<!-- HF_REPO_END -->",
            txt,
            flags=re.S,
        )
        updated = re.sub(
            r"<!-- HF_LINKS_START -->.*?<!-- HF_LINKS_END -->",
            f"<!-- HF_LINKS_START -->\n{links_table}\n<!-- HF_LINKS_END -->",
            updated,
            flags=re.S,
        )
        if updated != txt:
            open(path, "w", encoding="utf-8").write(updated)
            print(f"[SYNC] Updated Hugging Face links in {os.path.relpath(path, REPO_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description="Export Phase 1 (DS-GTA) 28.47M EMA inference weights & optionally push to HF Hub.")
    parser.add_argument("--ckpt_dir", type=str, default=DEFAULT_CKPT_DIR, help="Source training checkpoints directory")
    parser.add_argument("--export_dir", type=str, default=os.path.join(REPO_ROOT, "exports", "phase1_hf"), help="Output export directory")
    parser.add_argument("--bf16", action="store_true", help="Export weights in bfloat16 instead of FP32")
    parser.add_argument("--export_only", action="store_true", help="Export and verify locally without uploading to HF Hub")
    parser.add_argument("--push_to_hub", action="store_true", help="Upload exports/phase1_hf/ to Hugging Face Hub and sync markdown links")
    parser.add_argument("--repo_id", type=str, default="", help="Hugging Face Hub repo ID, e.g. username/ds-gta-ntu120")
    parser.add_argument("--private", action="store_true", help="Create/push to a private Hugging Face repo")
    args = parser.parse_args()

    if args.push_to_hub and args.export_only:
        raise ValueError("Cannot pass both --push_to_hub and --export_only.")
    if args.push_to_hub and not args.repo_id:
        raise ValueError("--repo_id <USER>/<REPO> is required when --push_to_hub is set.")

    os.makedirs(args.export_dir, exist_ok=True)
    dtype_str = "bfloat16" if args.bf16 else "float32"

    print("=" * 72)
    print(f" DS-GTA Phase 1 Inference Weight Export ({dtype_str})")
    print(f" Source: {args.ckpt_dir}")
    print(f" Output: {args.export_dir}")
    print("=" * 72)

    exported_records: List[dict] = []
    for idx, (out_name, rel_src, split_name, summary) in enumerate(EXPORT_SPECS):
        src_path = os.path.join(args.ckpt_dir, rel_src)
        if not os.path.exists(src_path):
            raise FileNotFoundError(f"Missing locked checkpoint: {src_path}")

        ckpt = torch.load(src_path, map_location="cpu", weights_only=False)
        inf_sd = extract_ema_inference_state_dict(ckpt, use_bf16=args.bf16)
        epoch = int(ckpt.get("epoch", -1))
        win_size = int(ckpt.get("window_size", 20))

        payload = {
            "model": "DS-GTA",
            "architecture": "DSGTAInferenceModel",
            "split": split_name,
            "source_checkpoint": rel_src,
            "epoch": epoch,
            "use_ema": True,
            "params": EXPECTED_INFERENCE_PARAMS,
            "params_m": 28.47,
            "dtype": dtype_str,
            "window_size": win_size,
            "num_frames": 6,
            "num_queries": 4,
            "embed_dim": 1024,
            "state_dict": inf_sd,
        }

        out_path = os.path.join(args.export_dir, out_name)
        torch.save(payload, out_path)
        n_params, size_mb = verify_exported_checkpoint(out_path, run_forward_check=(idx == 0))
        exported_records.append({
            "filename": out_name,
            "split": split_name,
            "epoch": epoch,
            "params": n_params,
            "size_mb": size_mb,
            "summary": summary,
        })
        print(f"  [OK] {out_name:26s} | Ep {epoch:3d} EMA | {n_params:,} params | {size_mb:6.2f} MB | strict=True PASS")

    # Copy cached SigLIP NTU-120 text embeddings
    emb_src = os.path.join(args.ckpt_dir, "siglip_ntu120_text_emb.pt")
    emb_dst = os.path.join(args.export_dir, "siglip_ntu120_text_emb.pt")
    if os.path.exists(emb_src):
        shutil.copy2(emb_src, emb_dst)
        emb_kb = os.path.getsize(emb_dst) / 1024.0
        print(f"  [OK] {'siglip_ntu120_text_emb.pt':26s} | copied ({emb_kb:.1f} KB)")
    else:
        print(f"  [WARN] Optional text embedding cache not found at {emb_src}")

    # Generate Hugging Face Model Card
    card_path = os.path.join(args.export_dir, "README.md")
    with open(card_path, "w", encoding="utf-8") as f:
        f.write(build_hf_model_card(exported_records, dtype_str))
    print(f"  [OK] {'README.md':26s} | Hugging Face Model Card generated")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=args.export_dir,
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload locked Phase 1 DS-GTA (28.47M EMA) inference weights",
        )
        print(f"[PUSHED] Uploaded {args.export_dir} -> https://huggingface.co/{args.repo_id}")
        sync_markdown_links(args.repo_id, exported_records)
    else:
        print("[DRY RUN] --export_only / local mode complete. No Hugging Face upload performed.")


if __name__ == "__main__":
    main()
