#!/usr/bin/env python3
"""
Reproducible AROB 2027 Presentation Data Graphics Suite (DS-GTA V3)

Generates:
  Main Slide Figures (AROB27/presentation/assets/main_charts/):
    1. fig1_linear_probe_sota.{png,svg}
    2. fig2_zeroshot_and_expert_comparison.{png,svg}
    3. fig3_crossmodal_retrieval.{png,svg}
    4. fig4_efficiency_latency_vram.{png,svg}
    5. fig5_training_convergence_5splits.{png,svg}

  Backup Q&A Figures (AROB27/presentation/assets/backup_qa/):
    4. qa4_top10_confused_pairs.{png,svg}
    5. qa5_v2_vs_v3_delta.{png,svg}

Single Source of Truth:
  - eval_artifacts/v3_analysis/v3_master_results.json
  - logs/phase1_v3_{14305,14308,14318,14319,14320}.log
  - logs/eval_v3_batch_phaseC.log (Top-10 LP confused pairs)
  - Published closed-set SSL & ZSL baselines verified from KB/PGMT_Master_Context.md

Terminology Guardrails:
  - Exclusively "expert" / "learner" (zero "teacher" / "student")
  - Exclusively "DS-GTA (Ours)" / "Our Learner" (zero overarching project acronym)
  - Exclusively "AROB 2027" (zero "ISAROB 2027")
"""

import json
import os
import re

os.environ.setdefault("MPLCONFIGDIR", "/nashome/nurul/PGMT_Code/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


BASE_DIR = "/nashome/nurul/PGMT_Code"
MASTER_JSON = os.path.join(BASE_DIR, "eval_artifacts/v3_analysis/v3_master_results.json")
BATCH_LOG = os.path.join(BASE_DIR, "logs/eval_v3_batch_phaseC.log")
ASSETS_DIR = os.path.join(BASE_DIR, "AROB27/presentation/assets")
MAIN_DIR = os.path.join(ASSETS_DIR, "main_charts")
QA_DIR = os.path.join(ASSETS_DIR, "backup_qa")

os.makedirs(MAIN_DIR, exist_ok=True)
os.makedirs(QA_DIR, exist_ok=True)

# Unified Projector-Ready Palette
TEAL_DARK = "#0F4C5C"
TEAL_MID = "#1B7A8C"
TEAL_LIGHT = "#5FA8B8"
CORAL = "#D95D39"
CORAL_SOFT = "#FDECE6"
TEAL_SOFT = "#E6F4F6"
SLATE_DARK = "#7A8B99"
SLATE_LIGHT = "#B0BEC5"
SLATE_TEXT = "#1E293B"
GRID_COL = "#E2E8F0"


def apply_global_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.1,
        "text.color": SLATE_TEXT,
        "axes.labelcolor": SLATE_TEXT,
        "xtick.color": SLATE_TEXT,
        "ytick.color": SLATE_TEXT,
        "svg.fonttype": "none",  # Keep text editable in SVG
    })


def clean_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_COL, linestyle="-", linewidth=0.9, alpha=0.9)


def save_dual(fig, out_dir: str, stem: str):
    for ext in ("png", "svg"):
        path = os.path.join(out_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.18)
    plt.close(fig)
    print(f"[+] Saved {os.path.join(out_dir, stem)}.{{png,svg}}")


# =====================================================================
# FIG 1: SELF-SUPERVISED FROZEN LINEAR PROBE (NTU-120 X-SUB & X-SET)
# =====================================================================
def make_fig1(master: dict):
    xsub_ours = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep150_best_val_ema"]["bn6144_lp"]
    xset_ours = master["locked_v3_benchmarks"]["xset_zsl0"]["ep100_ema"]["bn6144_lp"]

    methods = [
        "AimCLR (3s)\nAAAI'22",
        "HaLP\nCVPR'23",
        "ActCLR (3s)\nCVPR'23",
        "C2VL\nT-MM'24",
        "MAMP\nICCV'23",
        "DS-GTA (Ours)\n0 Labels · Frozen",
    ]
    xsub = [68.2, 71.1, 74.3, 76.0, 78.6, xsub_ours]
    xset = [68.8, 72.2, 75.7, 78.7, 79.1, xset_ours]

    x = np.arange(len(methods))
    w = 0.36

    fig, ax = plt.subplots(figsize=(13.6, 6.8), dpi=300)
    clean_axes(ax, grid_axis="y")

    c_xsub = [SLATE_DARK] * 5 + [TEAL_DARK]
    c_xset = [SLATE_LIGHT] * 5 + [TEAL_MID]

    bars1 = ax.bar(x - w / 2, xsub, w, color=c_xsub, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    bars2 = ax.bar(x + w / 2, xset, w, color=c_xset, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)

    # Highlight border on Ours
    bars1[-1].set_edgecolor("#082F39")
    bars1[-1].set_linewidth(1.6)
    bars2[-1].set_edgecolor("#082F39")
    bars2[-1].set_linewidth(1.6)

    for i, (b1, b2) in enumerate(zip(bars1, bars2)):
        is_ours = (i == len(methods) - 1)
        fs = 12.5 if is_ours else 11.8
        col1 = TEAL_DARK if is_ours else SLATE_TEXT
        col2 = TEAL_MID if is_ours else "#475569"
        fmt = "{:.2f}%" if is_ours else "{:.1f}%"
        ax.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 0.45,
                fmt.format(b1.get_height()), ha="center", va="bottom",
                fontsize=fs, fontweight="bold", color=col1)
        ax.text(b2.get_x() + b2.get_width() / 2, b2.get_height() + 0.45,
                fmt.format(b2.get_height()), ha="center", va="bottom",
                fontsize=fs, fontweight="bold", color=col2)

    # Subtle reference dashed line at MAMP X-Set (79.1%)
    ax.axhline(79.1, color=CORAL, linestyle="--", linewidth=1.3, alpha=0.65, zorder=2)
    ax.text(0.02, 79.45, "Prior SSL Best (MAMP X-Set: 79.1%)", fontsize=11.5,
            fontweight="bold", color=CORAL, ha="left", va="bottom")

    # Callout badge cleanly placed in top-right open region
    badge_txt = (
        f"Matches MAMP on X-Sub ({xsub_ours:.2f}%)\n"
        f"+{xset_ours - 79.1:.2f}% vs. MAMP on X-Set ({xset_ours:.2f}%)\n"
        "0 Action Labels  ·  24 Grounded Graph Tokens"
    )
    ax.text(
        0.985, 0.96, badge_txt, transform=ax.transAxes,
        ha="right", va="top", fontsize=12.0, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.55", facecolor=TEAL_SOFT, edgecolor=TEAL_DARK, linewidth=1.4),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=13.0, fontweight="bold")
    ax.get_xticklabels()[-1].set_color(TEAL_DARK)
    ax.set_ylabel("Frozen Linear Probe Top-1 Accuracy (%)", fontsize=14.0, fontweight="bold", labelpad=10)
    ax.set_ylim(58, 90.5)
    ax.tick_params(axis="y", labelsize=13.0)

    # Clean custom legend (top-left)
    handles = [
        mpatches.Patch(color=SLATE_DARK, label="Baselines — X-Sub"),
        mpatches.Patch(color=SLATE_LIGHT, label="Baselines — X-Set"),
        mpatches.Patch(color=TEAL_DARK, label="DS-GTA (Ours) — X-Sub"),
        mpatches.Patch(color=TEAL_MID, label="DS-GTA (Ours) — X-Set"),
    ]
    ax.legend(handles=handles, loc="upper left", ncol=2, frameon=True,
              facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=12.2)

    ax.set_title(
        "Self-Supervised Frozen Linear Probe on NTU RGB+D 120 (X-Sub & X-Set)",
        fontsize=17.5, fontweight="bold", pad=16, color=SLATE_TEXT,
    )
    plt.tight_layout()
    save_dual(fig, MAIN_DIR, "fig1_linear_probe_sota")


# =====================================================================
# FIG 2: 2-PANEL OPEN-VOCABULARY ZERO-SHOT & VISUAL EXPERT COMPARISON
# =====================================================================
def make_fig2(master: dict):
    z10_raw = master["locked_v3_benchmarks"]["xsub_zsl10"]["ep100_peak_ema"]["raw_ens3x"]["top1"]
    z10_cal = master["locked_v3_benchmarks"]["xsub_zsl10"]["ep100_peak_ema"]["cal_ctr_ens3x"]["top1"]
    z24_raw = 35.85  # Ep 150 raw peak from sweep
    z24_cal = master["locked_v3_benchmarks"]["xsub_zsl24"]["peak_top1"]  # 43.06
    z120_raw = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep150_best_val_ema"]["zsl120_raw_ens3x"]["top1"]
    z120_cal = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep150_best_val_ema"]["zsl120_cal_alpha1_ens3x_ctr_text"]["top1"]

    exp = master["frozen_rgb_siglip_large_visual_expert"]
    exp_120_raw = exp["xsub_120way"]["raw_alpha0"]["ens3x_raw_top1"]
    exp_120_cal = exp["xsub_120way"]["cal_alpha1"]["ens3x_ctr_top1"]
    exp_24_raw = exp["synse_96_24"]["raw_alpha0"]["ens3x_raw_top1"]
    exp_24_cal = exp["synse_96_24"]["cal_alpha1"]["ens3x_ctr_top1"]
    exp_10_raw = exp["synse_110_10"]["raw_alpha0"]["ens3x_raw_top1"]
    exp_10_cal = exp["synse_110_10"]["cal_alpha1"]["ens3x_ctr_top1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.4, 7.5), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.22})

    # ---------------- PANEL A: Official SynSE 110/10 & 96/24 ----------------
    clean_axes(ax1, grid_axis="y")
    m_names = [
        "MotionLLM\n1B · Sup",
        "SynSE\n15M · Sup",
        "SMIE\nSeen-Sup",
        "InternVL3-8B\n8B · Render",
        "DS-GTA (Ours)\n28.5M · 0-Lbl",
    ]
    v_110 = [49.80, 62.69, 65.74, 67.03, z10_raw]
    v_96 = [33.62, 38.70, 45.30, 58.33, z24_cal]

    x1 = np.arange(len(m_names))
    w1 = 0.37
    c110 = [SLATE_DARK, SLATE_DARK, SLATE_DARK, "#64748B", TEAL_DARK]
    c96 = [SLATE_LIGHT, SLATE_LIGHT, SLATE_LIGHT, "#94A3B8", TEAL_MID]

    b10 = ax1.bar(x1 - w1 / 2, v_110, w1, color=c110, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    b24 = ax1.bar(x1 + w1 / 2, v_96, w1, color=c96, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    b10[-1].set_edgecolor("#082F39"); b10[-1].set_linewidth(1.5)
    b24[-1].set_edgecolor("#082F39"); b24[-1].set_linewidth(1.5)
    b10[3].set_hatch("//"); b10[3].set_edgecolor("#FFFFFF")
    b24[3].set_hatch("//"); b24[3].set_edgecolor("#FFFFFF")

    for i, (ba, bb) in enumerate(zip(b10, b24)):
        is_ours = (i == len(m_names) - 1)
        fs = 11.8 if is_ours else 11.0
        ax1.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 1.1,
                 f"{ba.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=fs, fontweight="bold", color=TEAL_DARK if is_ours else SLATE_TEXT)
        ax1.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1.1,
                 f"{bb.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=fs, fontweight="bold", color=TEAL_MID if is_ours else "#475569")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(m_names, fontsize=11.0, fontweight="bold")
    ax1.get_xticklabels()[-1].set_color(TEAL_DARK)
    ax1.set_ylabel("Zero-Shot Unseen Top-1 Accuracy (%)", fontsize=13.5, fontweight="bold", labelpad=8)
    ax1.set_ylim(0, 99)
    ax1.tick_params(axis="y", labelsize=12.5)
    ax1.set_title("(a) Official SynSE 110/10 & 96/24 Zero-Shot Benchmark", fontsize=15.5, fontweight="bold", pad=12)

    h1 = [
        mpatches.Patch(color=SLATE_DARK, label="Baselines: 110/10"),
        mpatches.Patch(color=SLATE_LIGHT, label="Baselines: 96/24"),
        mpatches.Patch(color=TEAL_DARK, label="DS-GTA: 110/10"),
        mpatches.Patch(color=TEAL_MID, label="DS-GTA: 96/24"),
    ]
    ax1.legend(handles=h1, loc="upper left", ncol=2, frameon=True,
               facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=10.5, columnspacing=1.0, handlelength=1.4)

    ax1.text(
        0.985, 0.855,
        "Beats 8B Rendered InternVL3\non 110/10 (280× smaller, 0-Lbl)",
        transform=ax1.transAxes, ha="right", va="top", fontsize=10.6, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.4", facecolor=TEAL_SOFT, edgecolor=TEAL_DARK, linewidth=1.2),
    )

    # ---------------- PANEL B: Learner vs. Frozen Visual Expert ----------------
    clean_axes(ax2, grid_axis="y")
    g_labels = [
        "Raw", "Cal.",
        "Raw", "Cal.",
        "Raw", "Cal.",
    ]
    ours_vals = [z120_raw, z120_cal, z24_raw, z24_cal, z10_raw, z10_cal]
    exp_vals = [exp_120_raw, exp_120_cal, exp_24_raw, exp_24_cal, exp_10_raw, exp_10_cal]

    ax2.axvspan(-0.5, 1.5, color="#F8FAFC", zorder=0)
    ax2.axvspan(1.5, 3.5, color="#FFFFFF", zorder=0)
    ax2.axvspan(3.5, 5.5, color="#F8FAFC", zorder=0)
    ax2.axvline(1.5, color="#CBD5E1", linestyle=":", linewidth=1.3, zorder=1)
    ax2.axvline(3.5, color="#CBD5E1", linestyle=":", linewidth=1.3, zorder=1)

    x2 = np.arange(len(g_labels))
    w2 = 0.37
    bo = ax2.bar(x2 - w2 / 2, ours_vals, w2, color=TEAL_DARK, edgecolor="#FFFFFF", linewidth=1.0,
                 label="DS-GTA Learner (28.5M · Skel-Only)", zorder=3)
    be = ax2.bar(x2 + w2 / 2, exp_vals, w2, color=CORAL, edgecolor="#FFFFFF", linewidth=1.0,
                 label="Frozen SigLIP-Large Expert (439M · RGB)", zorder=3)

    for b in bo:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.1,
                 f"{b.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=11.0, fontweight="bold", color=TEAL_DARK)
    for b in be:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.1,
                 f"{b.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=11.0, fontweight="bold", color=CORAL)

    # Clean group zone headers below x-ticks via second text row
    for gx, gtitle in [(0.5, "120-Way X-Sub"), (2.5, "SynSE 96/24"), (4.5, "SynSE 110/10")]:
        ax2.text(gx, -8.8, gtitle, ha="center", va="top", fontsize=12.0, fontweight="bold", color=SLATE_TEXT)

    ax2.annotate(
        "+2.21% vs. 15.4× larger\ncalibrated RGB expert\n(+12.52% uncalibrated)",
        xy=(1 - w2 / 2, z120_cal + 5.5),
        xytext=(0.82, 54.5),
        ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=TEAL_SOFT, edgecolor=TEAL_DARK, linewidth=1.3),
        arrowprops=dict(arrowstyle="->", color=TEAL_DARK, lw=1.8, connectionstyle="arc3,rad=0.12"),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(g_labels, fontsize=11.8, fontweight="bold")
    ax2.set_ylabel("Zero-Shot Top-1 Accuracy (%)", fontsize=13.5, fontweight="bold", labelpad=8)
    ax2.set_ylim(0, 96)
    ax2.tick_params(axis="y", labelsize=12.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=11.2)
    ax2.set_title("(b) Our Learner (28.5M Skel) vs. Frozen Visual Expert (439M RGB)", fontsize=15.5, fontweight="bold", pad=12)

    fig.suptitle(
        "Open-Vocabulary Zero-Shot Action Recognition with Zero Action Labels (NTU-120)",
        fontsize=18.0, fontweight="bold", y=1.02, color=SLATE_TEXT,
    )
    plt.tight_layout()
    save_dual(fig, MAIN_DIR, "fig2_zeroshot_and_expert_comparison")


# =====================================================================
# FIG 3: STRICT INDUCTIVE & FULL-CORPUS CROSS-MODAL RETRIEVAL
# =====================================================================
def make_fig3(master: dict):
    xsub_g = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep100_ema"]
    xset_g = master["locked_v3_benchmarks"]["xset_zsl0"]["ep100_ema"]
    all_f = master["locked_v3_benchmarks"]["all_zsl0"]["ep200_latest_ema"]

    groups = [
        "X-Sub Inductive (Geo)\nSkel → RGB (N=51.1k)",
        "X-Sub Inductive (Geo)\nRGB → Skel (N=51.1k)",
        "X-Set Inductive (Geo)\nSkel → RGB (N=59.7k)",
        "All-Corpus (Fused)\nSkel → RGB (N=114.5k)",
    ]
    t1 = [
        xsub_g["geo_retrieval_s2r"]["top1"],
        xsub_g["geo_retrieval_r2s"]["top1"],
        xset_g["geo_retrieval_s2r"]["top1"],
        all_f["fused_s2r"]["top1"],
    ]
    t5 = [
        xsub_g["geo_retrieval_s2r"]["top5"],
        xsub_g["geo_retrieval_r2s"]["top5"],
        xset_g["geo_retrieval_s2r"]["top5"],
        all_f["fused_s2r"]["top5"],
    ]
    t10 = [
        xsub_g["geo_retrieval_s2r"]["top10"],
        xsub_g["geo_retrieval_r2s"]["top10"],
        xset_g["geo_retrieval_s2r"]["top10"],
        all_f["fused_s2r"]["top10"],
    ]

    x = np.arange(len(groups))
    w = 0.25

    fig, ax = plt.subplots(figsize=(14.0, 6.8), dpi=300)
    clean_axes(ax, grid_axis="y")

    # Visual separator between Strict Inductive (0..2) and Full-Corpus Capacity (3)
    ax.axvline(2.5, color="#94A3B8", linestyle="--", linewidth=1.4, zorder=2)
    ax.axvspan(2.5, 3.6, color="#F8FAFC", zorder=0)

    b1 = ax.bar(x - w, t1, w, color=TEAL_DARK, edgecolor="#FFFFFF", linewidth=1.0, label="Top-1 Recall (%)", zorder=3)
    b5 = ax.bar(x, t5, w, color=TEAL_MID, edgecolor="#FFFFFF", linewidth=1.0, label="Top-5 Recall (%)", zorder=3)
    b10 = ax.bar(x + w, t10, w, color=TEAL_LIGHT, edgecolor="#FFFFFF", linewidth=1.0, label="Top-10 Recall (%)", zorder=3)

    for bars, col in [(b1, TEAL_DARK), (b5, TEAL_MID), (b10, "#2C6E7E")]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                    f"{bar.get_height():.2f}%", ha="center", va="bottom",
                    fontsize=11.5, fontweight="bold", color=col)

    # Cosine Margin badges
    margin_badges = [
        (0.5, 98.5, f"Geo Cosine Margin: +{xsub_g['geo_margin']:.2f}\n(Unseen Subjects · Chance 0.002%)"),
        (2.0, 95.5, f"Geo Cosine Margin: +{xset_g['geo_margin']:.2f}\n(Unseen Camera Setups)"),
        (3.0, 108.5, f"Geo Margin: +{all_f['geo_margin']:.2f}  |  Full-Corpus Capacity"),
    ]
    for mx, my, mtxt in margin_badges:
        ax.text(
            mx, my, mtxt, ha="center", va="bottom", fontsize=11.2, fontweight="bold", color=CORAL,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=CORAL_SOFT, edgecolor=CORAL, linewidth=1.25),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=12.5, fontweight="bold")
    ax.set_ylabel("Cross-Modal Instance Retrieval Recall (%)", fontsize=14.0, fontweight="bold", labelpad=10)
    ax.set_ylim(0, 120)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=13.0)
    ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=12.5)
    ax.set_title(
        "Cross-Modal Skeleton ↔ RGB Instance Retrieval (Strict Inductive vs. Full-Corpus Capacity)",
        fontsize=17.0, fontweight="bold", pad=16, color=SLATE_TEXT,
    )
    plt.tight_layout()
    save_dual(fig, MAIN_DIR, "fig3_crossmodal_retrieval")


# =====================================================================
# FIG 4: 2-PANEL RENDER-FREE REAL-TIME EFFICIENCY (LATENCY, VRAM, TOKENS)
# =====================================================================
def make_fig4(master: dict):
    eff = master["efficiency_and_compute"]
    rtx_ms = eff["nvidia_rtx_4070_bf16"]["b1_warmed"]["e2e_plus_120way_zsl_ms"]
    rtx_hz = eff["nvidia_rtx_4070_bf16"]["b1_warmed"]["e2e_plus_120way_zsl_hz"]
    rtx_vram_gb = eff["nvidia_rtx_4070_bf16"]["b1_warmed"]["peak_vram_mb"] / 1024.0

    h100_ms = eff["nvidia_h100_nvl_bf16"]["b1_warmed"]["e2e_plus_120way_zsl_ms"]
    h100_hz = eff["nvidia_h100_nvl_bf16"]["b1_warmed"]["e2e_plus_120way_zsl_hz"]
    h100_vram_gb = eff["nvidia_h100_nvl_bf16"]["b1_warmed"]["peak_vram_mb"] / 1024.0
    gflops = eff["compute_gflops_b1"]["end_to_end_skeleton_only"]

    fig = plt.figure(figsize=(18.4, 7.2), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.26, 1.0], height_ratios=[1.15, 1.0], wspace=0.44, hspace=0.48)

    # ---------------- PANEL A: B=1 Latency & Update Rate ----------------
    axA = fig.add_subplot(gs[:, 0])
    clean_axes(axA, grid_axis="x")

    y_pos = np.arange(4)
    y_labels = [
        "DS-GTA Learner\n(H100 NVL · Skel-Only)",
        "DS-GTA Learner\n(RTX 4070 · Skel-Only)",
        "SkeletonLLM Pre-LLM\n(RTX 4090 · Render+Vis)",
        "SkeletonLLM Full E2E\n(RTX 4090 · Rendered)",
    ]

    h = 0.52
    axA.barh(y_pos[0], h100_ms, height=h, color=TEAL_DARK, edgecolor="#082F39", linewidth=1.2, zorder=3,
             label="DS-GTA Learner (28.5M · Render-Free)")
    axA.barh(y_pos[1], rtx_ms, height=h, color=TEAL_MID, edgecolor="#082F39", linewidth=1.2, zorder=3)

    axA.barh(y_pos[2], 20.4, height=h, color=CORAL, edgecolor="#FFFFFF", linewidth=1.0, zorder=3,
             label="3D→2D Rendering (20.4 ms)")
    axA.barh(y_pos[2], 46.2, left=20.4, height=h, color=SLATE_DARK, edgecolor="#FFFFFF", linewidth=1.0, zorder=3,
             label="Dense Vision Backbone (46.2 ms)")

    axA.barh(y_pos[3], 20.4, height=h, color=CORAL, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    axA.barh(y_pos[3], 46.2, left=20.4, height=h, color=SLATE_DARK, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    axA.barh(y_pos[3], 125.0, left=66.6, height=h, color=SLATE_LIGHT, edgecolor="#FFFFFF", linewidth=1.0, zorder=3,
             label="8B LLM Decode (+125.0 ms)")

    axA.axvline(16.67, color=CORAL, linestyle="--", linewidth=2.0, zorder=4)
    axA.text(20.0, 1.52, "60 Hz Sensor Threshold (16.67 ms)",
             fontsize=11.3, fontweight="bold", color=CORAL, va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.32", facecolor=CORAL_SOFT, edgecolor=CORAL, linewidth=1.1))

    axA.text(h100_ms + 3.0, y_pos[0], f"{h100_ms:.2f} ms ({h100_hz:.1f} Hz) · 11.1× vs Pre-LLM",
             va="center", ha="left", fontsize=11.8, fontweight="bold", color=TEAL_DARK)
    axA.text(rtx_ms + 3.0, y_pos[1], f"{rtx_ms:.2f} ms ({rtx_hz:.1f} Hz) · 9.7× vs Pre-LLM",
             va="center", ha="left", fontsize=11.8, fontweight="bold", color=TEAL_MID)
    axA.text(66.6 + 3.0, y_pos[2], "66.6 ms (15.0 Hz)",
             va="center", ha="left", fontsize=11.8, fontweight="bold", color=SLATE_TEXT)
    axA.text(191.6 + 3.0, y_pos[3], "191.6 ms\n(5.2 Hz)",
             va="center", ha="left", fontsize=11.8, fontweight="bold", color=SLATE_TEXT)

    axA.set_yticks(y_pos)
    axA.set_yticklabels(y_labels, fontsize=12.2, fontweight="bold")
    axA.get_yticklabels()[0].set_color(TEAL_DARK)
    axA.get_yticklabels()[1].set_color(TEAL_MID)
    axA.set_xlabel("Single-Clip (B = 1) Inference Latency (ms) — Lower is Better", fontsize=13.5, fontweight="bold", labelpad=8)
    axA.set_xlim(0, 250)
    axA.set_ylim(-0.6, 3.65)
    axA.tick_params(axis="x", labelsize=12.5)
    # Place legend cleanly below Panel (a) so zero bars/labels are ever overlapped
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=2, frameon=True,
               facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=10.8, columnspacing=1.2)
    axA.set_title("(a) Single-Clip (B = 1) Latency & Real-Time Update Rate", fontsize=15.5, fontweight="bold", pad=12)

    # ---------------- PANEL B1: Peak Inference VRAM (GB) ----------------
    axB1 = fig.add_subplot(gs[0, 1])
    clean_axes(axB1, grid_axis="x")
    v_labels = ["DS-GTA (RTX 4070)", "DS-GTA (H100 NVL)", "SkeletonLLM (RTX 4090)"]
    v_vals = [rtx_vram_gb, h100_vram_gb, 15.50]
    v_cols = [TEAL_MID, TEAL_DARK, SLATE_DARK]
    yv = np.arange(3)
    axB1.barh(yv, v_vals, height=0.56, color=v_cols, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    axB1.text(rtx_vram_gb + 0.35, 0, f"0.18 GB (183 MB)  ·  85× lower", va="center", fontsize=12.0, fontweight="bold", color=TEAL_MID)
    axB1.text(h100_vram_gb + 0.35, 1, f"0.27 GB (273 MB)  ·  57× lower", va="center", fontsize=12.0, fontweight="bold", color=TEAL_DARK)
    axB1.text(15.50 + 0.35, 2, "15.50 GB", va="center", fontsize=12.0, fontweight="bold", color=SLATE_TEXT)

    axB1.set_yticks(yv)
    axB1.set_yticklabels(v_labels, fontsize=12.0, fontweight="bold")
    axB1.get_yticklabels()[0].set_color(TEAL_MID)
    axB1.get_yticklabels()[1].set_color(TEAL_DARK)
    axB1.set_xlabel("Peak Inference VRAM (GB, B = 1)", fontsize=12.5, fontweight="bold")
    axB1.set_xlim(0, 21.5)
    axB1.tick_params(axis="x", labelsize=12.0)
    axB1.set_title("(b) Memory Footprint & Token Compactness", fontsize=15.5, fontweight="bold", pad=10)

    # ---------------- PANEL B2: Tokens per Clip + GFLOPs Badge ----------------
    axB2 = fig.add_subplot(gs[1, 1])
    clean_axes(axB2, grid_axis="x")
    t_labels = ["DS-GTA (Ours)", "SkeletonLLM (Rendered)"]
    t_vals = [24, 3072]
    yt = np.arange(2)
    axB2.barh(yt, t_vals, height=0.52, color=[TEAL_DARK, SLATE_DARK], edgecolor="#FFFFFF", linewidth=1.0, zorder=3)
    axB2.text(24 + 75, 0, "24 Grounded Tokens  ·  128× reduction", va="center", fontsize=12.2, fontweight="bold", color=TEAL_DARK)
    axB2.text(3072 + 75, 1, "3,072", va="center", fontsize=12.2, fontweight="bold", color=SLATE_TEXT)

    axB2.set_yticks(yt)
    axB2.set_yticklabels(t_labels, fontsize=12.0, fontweight="bold")
    axB2.get_yticklabels()[0].set_color(TEAL_DARK)
    axB2.set_xlabel("Visual / Kinematic Tokens per Clip", fontsize=12.5, fontweight="bold")
    axB2.set_xlim(0, 4150)
    axB2.tick_params(axis="x", labelsize=12.0)

    # Hardware-independent GFLOPs badge below Panel B2
    fig.text(
        0.735, -0.02,
        f"Hardware-Independent Compute (B = 1):  {gflops:.2f} GFLOPs   |   Inference Learner: 28.47M Params",
        ha="center", va="top", fontsize=12.2, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=TEAL_SOFT, edgecolor=TEAL_DARK, linewidth=1.3),
    )

    fig.suptitle(
        "Render-Free Real-Time Efficiency on Graph-Structured 3D Skeletal Data (BF16)",
        fontsize=18.0, fontweight="bold", y=1.01, color=SLATE_TEXT,
    )
    save_dual(fig, MAIN_DIR, "fig4_efficiency_latency_vram")


# =====================================================================
# FIG 5: 200-EPOCH STABILITY ACROSS ALL 5 SPLITS (1,000 TOTAL EPOCHS)
# =====================================================================
def parse_training_log(log_path: str):
    txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()
    loss_eps, loss_vals = [], []
    for m in re.finditer(r"Epoch\s+(\d+)/200\s+Complete\s*\|\s*Tot:\s*([0-9.]+)", txt):
        loss_eps.append(int(m.group(1)))
        loss_vals.append(float(m.group(2)))

    val_eps, motsens, qorth = [], [], []
    for m in re.finditer(r"\[(?:VAL|DIAG)\s+Ep\s+(\d+)\].*?MotSens:\s*([0-9.]+)\s*\|\s*QOrth:\s*([0-9.]+)", txt):
        val_eps.append(int(m.group(1)))
        motsens.append(float(m.group(2)))
        qorth.append(float(m.group(3)))

    return (np.array(loss_eps), np.array(loss_vals)), (np.array(val_eps), np.array(motsens), np.array(qorth))


def make_fig5():
    splits = [
        ("X-Sub (120-Way)", 14305, TEAL_DARK),
        ("X-Set (120-Way)", 14308, TEAL_MID),
        ("All-120 (Full Corpus)", 14318, CORAL),
        ("SynSE 110/10", 14319, "#3B7A57"),
        ("SynSE 96/24", 14320, "#64748B"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 6.6), dpi=300)
    clean_axes(ax1, grid_axis="y")
    clean_axes(ax2, grid_axis="y")

    final_losses = []
    final_mots, final_qorths = [], []

    for name, jid, col in splits:
        p = os.path.join(BASE_DIR, f"logs/phase1_v3_{jid}.log")
        (leps, lvals), (veps, ms, qo) = parse_training_log(p)
        ax1.plot(leps, lvals, label=f"{name} (Ep200: {lvals[-1]:.2f})", color=col, linewidth=2.2, alpha=0.92)
        ax2.plot(veps, ms, label=f"{name}", color=col, linewidth=2.1, linestyle="-", alpha=0.92)
        ax2.plot(veps, qo, color=col, linewidth=2.0, linestyle="--", alpha=0.88)
        final_losses.append(lvals[-1])
        final_mots.append(ms[-1])
        final_qorths.append(qo[-1])

    # Panel A annotations
    ax1.axvline(121, color="#475569", linestyle=":", linewidth=1.6, zorder=1)
    ax1.text(124.0, 4.95, "Ep 121:\nCross-Modal Taper\n(1.00 → 0.55)", fontsize=11.3, fontweight="bold",
             color="#475569", va="top", ha="left")
    ax1.text(
        0.985, 0.96,
        f"0 NaNs / 0 Collapses\nacross 1,000 Total Epochs (5 × 200)\nFinal Loss Range: {min(final_losses):.2f} – {max(final_losses):.2f}",
        transform=ax1.transAxes, ha="right", va="top", fontsize=11.3, fontweight="bold", color=TEAL_DARK, zorder=10,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=TEAL_SOFT, edgecolor=TEAL_DARK, linewidth=1.3),
    )
    ax1.set_xlabel("Training Epoch", fontsize=13.5, fontweight="bold", labelpad=8)
    ax1.set_ylabel("Epoch-Mean Multi-Objective Loss", fontsize=13.5, fontweight="bold", labelpad=8)
    ax1.set_xlim(1, 205)
    ax1.set_ylim(1.0, 6.4)
    ax1.tick_params(labelsize=12.5)
    ax1.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=11.0)
    ax1.set_title("(a) 200-Epoch Total Loss Convergence Across All 5 Splits", fontsize=15.2, fontweight="bold", pad=12)

    # Panel B annotations (single unified 0.00-0.31 scale for MotSens & QOrth)
    ax2.axhspan(min(final_mots) - 0.01, max(final_mots) + 0.01, color=TEAL_SOFT, alpha=0.55, zorder=0)
    ax2.axhspan(min(final_qorths) - 0.006, max(final_qorths) + 0.006, color=CORAL_SOFT, alpha=0.65, zorder=0)

    ax2.text(
        198, max(final_mots) + 0.022,
        f"MotSens (Solid Lines)\nFinal: {min(final_mots):.3f} – {max(final_mots):.3f}  (Active Motion)",
        ha="right", va="bottom", fontsize=11.5, fontweight="bold", color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=TEAL_DARK, linewidth=1.15),
    )
    ax2.text(
        198, max(final_qorths) + 0.018,
        f"QOrth (Dashed Lines)\nFinal: {min(final_qorths):.3f} – {max(final_qorths):.3f}  (24 Orthogonal Tokens)",
        ha="right", va="bottom", fontsize=11.5, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=CORAL, linewidth=1.15),
    )

    ax2.set_xlabel("Validation Epoch (Every 5 Epochs)", fontsize=13.5, fontweight="bold", labelpad=8)
    ax2.set_ylabel("Kinematic Health Score (MotSens / QOrth)", fontsize=13.5, fontweight="bold", labelpad=8)
    ax2.set_xlim(5, 205)
    ax2.set_ylim(0.0, 0.32)
    ax2.tick_params(labelsize=12.5)
    ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=10.5)
    ax2.set_title("(b) Kinematic Health: Motion Sensitivity & Query Orthogonality", fontsize=15.2, fontweight="bold", pad=12)

    fig.suptitle(
        "Training Stability & Representation Health Across All 5 NTU-120 Splits (DS-GTA V3)",
        fontsize=18.0, fontweight="bold", y=1.02, color=SLATE_TEXT,
    )
    plt.tight_layout()
    save_dual(fig, MAIN_DIR, "fig5_training_convergence_5splits")


# =====================================================================
# QA4: TOP-10 MOST CONFUSED ACTION PAIRS (X-SUB BN6144 LP)
# =====================================================================
def parse_top10_lp_confused():
    txt = open(BATCH_LOG, "r", encoding="utf-8").read()
    m = re.search(
        r"--- Top-10 Most Confused Action Pairs: xsub_zsl0 BN6144 Linear Probe.*?---(.*?)--- Top-10 Most Confused Action Pairs: xsub_zsl0 120-Way",
        txt,
        flags=re.S,
    )
    rows = []
    for line in m.group(1).splitlines():
        rm = re.search(r"\|\s*(A\d{3}\s+[^|]+?)\s*->\s*(A\d{3}\s+[^|]+?)\s*\|\s*(\d+)\s*\|\s*([0-9.]+)%", line)
        if rm:
            rows.append((rm.group(1).strip(), rm.group(2).strip(), int(rm.group(3)), float(rm.group(4))))
    return rows


def make_qa4():
    rows = parse_top10_lp_confused()
    assert len(rows) == 10, f"Expected 10 confused pairs, got {len(rows)}"

    # Shorten two long NTU names cleanly for crisp projector layout
    def _clean(s: str) -> str:
        s = s.replace("other person with something", "person w/ object")
        s = s.replace("wield knife towards other person", "wield knife at person")
        s = s.replace("put something into a bag", "put into bag")
        s = s.replace("take something out of a bag", "take out of bag")
        s = s.replace("playing with phone or tablet", "phone / tablet")
        return s

    labels = [f"{_clean(t)}  →  {_clean(p)}" for t, p, _, _ in rows][::-1]
    pcts = [pct for _, _, _, pct in rows][::-1]
    cnts = [cnt for _, _, cnt, _ in rows][::-1]

    # Highlight pure fine-finger/small-object ambiguity (9/10) vs temporal direction (put/take bag)
    cols = [CORAL if "bag" in lbl else TEAL_DARK for lbl in labels]

    fig, ax = plt.subplots(figsize=(14.4, 7.2), dpi=300)
    clean_axes(ax, grid_axis="x")
    y = np.arange(len(labels))
    bars = ax.barh(y, pcts, height=0.62, color=cols, edgecolor="#FFFFFF", linewidth=1.0, zorder=3)

    for b, pct, cnt in zip(bars, pcts, cnts):
        ax.text(b.get_width() + 0.55, b.get_y() + b.get_height() / 2,
                f"{pct:.2f}%  ({cnt} clips)", va="center", ha="left",
                fontsize=12.0, fontweight="bold", color=SLATE_TEXT)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.8, fontweight="bold")
    ax.set_xlabel("Confusion Rate (% of Ground-Truth Class Clips)", fontsize=13.5, fontweight="bold", labelpad=8)
    ax.set_xlim(0, 36.5)
    ax.tick_params(axis="x", labelsize=12.5)

    handles = [
        mpatches.Patch(color=TEAL_DARK, label="Fine-Finger / Small-Object Ambiguity (Invisible to 25-Joint Skeleton)"),
        mpatches.Patch(color=CORAL, label="Temporal Direction Pair (Put Into vs. Take Out of Bag)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2,
              frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=11.2)
    ax.set_title(
        "Diagnostic Error Analysis: Top-10 Most Confused Action Pairs (X-Sub BN6144 LP, 78.62% Overall)",
        fontsize=16.5, fontweight="bold", pad=42, color=SLATE_TEXT,
    )
    plt.tight_layout()
    save_dual(fig, QA_DIR, "qa4_top10_confused_pairs")


# =====================================================================
# QA5: PRIOR V2 VS. DS-GTA V3 DELTA (HIDDEN Q&A DEFENSE)
# =====================================================================
def make_qa5(master: dict):
    v3_xsub_lp = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep150_best_val_ema"]["bn6144_lp"]
    v3_xset_lp = master["locked_v3_benchmarks"]["xset_zsl0"]["ep100_ema"]["bn6144_lp"]
    v3_z10 = master["locked_v3_benchmarks"]["xsub_zsl10"]["ep100_peak_ema"]["raw_ens3x"]["top1"]
    v3_z24 = master["locked_v3_benchmarks"]["xsub_zsl24"]["peak_top1"]
    v3_ret = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep100_ema"]["geo_retrieval_s2r"]["top1"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 6.6), dpi=300, gridspec_kw={"width_ratios": [3.0, 1.05]})

    # Panel A: Accuracy & Retrieval % Gains
    clean_axes(ax1, grid_axis="y")
    metrics = [
        "X-Sub LP\n(BN6144)",
        "X-Set LP\n(BN6144)",
        "SynSE 110/10\n(0 Labels)",
        "SynSE 96/24\n(0 Labels)",
        "Inductive Geo\nRet. Top-1",
    ]
    v2_vals = [71.70, 73.60, 63.56, 36.68, 55.91]
    v3_vals = [v3_xsub_lp, v3_xset_lp, v3_z10, v3_z24, v3_ret]

    x = np.arange(len(metrics))
    w = 0.36
    b2 = ax1.bar(x - w / 2, v2_vals, w, color=SLATE_LIGHT, edgecolor="#64748B", linewidth=1.0,
                 label="Prior Baseline (V2 · 26.6M)", zorder=3)
    b3 = ax1.bar(x + w / 2, v3_vals, w, color=TEAL_DARK, edgecolor="#082F39", linewidth=1.3,
                 label="DS-GTA Final (V3 · 28.5M)", zorder=3)

    for ba, bb in zip(b2, b3):
        delta = bb.get_height() - ba.get_height()
        ax1.text(ba.get_x() + ba.get_width() / 2, ba.get_height() + 1.0,
                 f"{ba.get_height():.2f}%", ha="center", va="bottom",
                 fontsize=11.5, fontweight="bold", color="#475569")
        ax1.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 1.0,
                 f"{bb.get_height():.2f}%", ha="center", va="bottom",
                 fontsize=12.0, fontweight="bold", color=TEAL_DARK)
        ax1.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 6.4,
                 f"+{delta:.2f}%", ha="center", va="bottom",
                 fontsize=11.2, fontweight="bold", color=CORAL,
                 bbox=dict(boxstyle="round,pad=0.25", facecolor=CORAL_SOFT, edgecolor=CORAL, linewidth=1.1))

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=12.5, fontweight="bold")
    ax1.set_ylabel("Score (%)", fontsize=13.5, fontweight="bold", labelpad=8)
    ax1.set_ylim(0, 99)
    ax1.tick_params(axis="y", labelsize=12.5)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COL, fontsize=12.0)
    ax1.set_title("(a) Consistent Gains Across All 5 Primary Benchmarks", fontsize=15.0, fontweight="bold", pad=12)

    # Panel B: Motion Sensitivity (MotSens) 52x Jump
    clean_axes(ax2, grid_axis="y")
    xm = np.arange(2)
    m_vals = [0.004, 0.208]
    bm = ax2.bar(xm, m_vals, width=0.52, color=[SLATE_LIGHT, TEAL_MID], edgecolor=["#64748B", "#082F39"], linewidth=1.3, zorder=3)
    ax2.text(0, 0.004 + 0.007, "0.004", ha="center", va="bottom", fontsize=12.5, fontweight="bold", color="#475569")
    ax2.text(1, 0.208 + 0.007, "0.208", ha="center", va="bottom", fontsize=13.0, fontweight="bold", color=TEAL_DARK)
    ax2.text(
        1.0, 0.245, "52× Motion\nSensitivity Gain", ha="center", va="bottom",
        fontsize=12.0, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=CORAL_SOFT, edgecolor=CORAL, linewidth=1.2),
    )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(["Prior (V2)", "DS-GTA (V3)"], fontsize=12.5, fontweight="bold")
    ax2.get_xticklabels()[1].set_color(TEAL_DARK)
    ax2.set_ylabel("Motion Sensitivity (MotSens)", fontsize=13.0, fontweight="bold")
    ax2.set_ylim(0, 0.305)
    ax2.tick_params(axis="y", labelsize=12.0)
    ax2.set_title("(b) Kinematic Motion Utilization", fontsize=15.0, fontweight="bold", pad=12)

    fig.suptitle(
        "Q&A Ablation Reference: Architecture & Objective Upgrade Impact (V2 → V3)",
        fontsize=17.5, fontweight="bold", y=1.02, color=SLATE_TEXT,
    )
    plt.tight_layout()
    save_dual(fig, QA_DIR, "qa5_v2_vs_v3_delta")


def main():
    apply_global_style()
    with open(MASTER_JSON, "r", encoding="utf-8") as f:
        master = json.load(f)

    make_fig1(master)
    make_fig2(master)
    make_fig3(master)
    make_fig4(master)
    make_fig5()
    make_qa4()
    make_qa5(master)
    print("[*] All AROB 2027 presentation charts generated cleanly.")


if __name__ == "__main__":
    main()
