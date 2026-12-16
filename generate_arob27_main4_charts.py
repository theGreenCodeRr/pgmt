#!/usr/bin/env python3
"""
Regenerate AROB 2027 Main Presentation Charts — 4-Figure Unified Redesign (DS-GTA V3)

Generates ONLY the 4 main figures inside AROB27/presentation/assets/main_charts/:
  1. main1_training_convergence.{png,svg}
  2. main2_linear_probe.{png,svg}
  3. main3_synse_zeroshot.{png,svg}
  4. main4_zsl120_and_retrieval.{png,svg}

Strict Rules:
  - ZERO smoothing / moving-average filtering on any training curve (raw epoch-mean logs).
  - Unified 3-color palette:
      Teal-Green (#0F766E), Dark Navy (#1B365D), Light/Pale Blue (#93C5FD / #BFDBFE),
      Neutral Gray (#94A3B8 / #CBD5E1) for Random Chance only.
  - NO outer figure-level titles, NO callout boxes, NO annotation arrows, NO threshold lines.
  - Strict terminology: "expert" / "learner" and "DS-GTA (Ours)" only.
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
MAIN_DIR = os.path.join(BASE_DIR, "AROB27/presentation/assets/main_charts")
os.makedirs(MAIN_DIR, exist_ok=True)

# Unified 3-Color Academic Palette (+ Neutral Gray for Random Chance only)
TEAL = "#0F766E"
NAVY = "#1B365D"
BLUE_MED = "#2563EB"
BLUE_LIGHT = "#93C5FD"
BLUE_PALE = "#BFDBFE"
SLATE = "#64748B"
GRAY_DARK = "#94A3B8"
GRAY_LIGHT = "#CBD5E1"
GRID_COL = "#CBD5E1"
TEXT_COL = "#0F172A"


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#475569",
        "axes.linewidth": 1.0,
        "text.color": TEXT_COL,
        "axes.labelcolor": TEXT_COL,
        "xtick.color": TEXT_COL,
        "ytick.color": TEXT_COL,
        "svg.fonttype": "none",
    })


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_COL, linestyle="--", linewidth=0.8, alpha=0.75)


def save_dual(fig, stem: str):
    for ext in ("png", "svg"):
        p = os.path.join(MAIN_DIR, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)
    print(f"[+] Saved {os.path.join(MAIN_DIR, stem)}.{{png,svg}}")


# =====================================================================
# LOG PARSER (ZERO SMOOTHING — RAW EPOCH-MEAN & VALIDATION PROBE VALUES)
# =====================================================================
def parse_raw_v3_log(log_path: str):
    txt = open(log_path, "r", encoding="utf-8", errors="ignore").read()

    ep_loss = {}
    pat_loss = re.compile(
        r"Epoch\s+(\d+)/200\s+Complete\s*\|\s*Tot:\s*([0-9.]+)\s*\|"
        r".*?VIC:\s*([0-9.]+)\s*\|\s*MAMP:\s*([0-9.]+)\s*\|"
        r".*?SemG:\s*([0-9.]+)\s*\|\s*Delta:\s*([0-9.]+)\s*\|\s*GeoG:\s*([0-9.]+)"
    )
    for m in pat_loss.finditer(txt):
        ep = int(m.group(1))
        ep_loss[ep] = {
            "Tot": float(m.group(2)),
            "VIC": float(m.group(3)),
            "MAMP": float(m.group(4)),
            "SemG": float(m.group(5)),
            "Delta": float(m.group(6)),
            "GeoG": float(m.group(7)),
        }

    ep_val = {}
    pat_val = re.compile(
        r"\[(?:VAL|DIAG)\s+Ep\s+(\d+)\]\s*1-NN\(BB\):\s*([0-9.]+)%\s*\|\s*1-NN\(Temp6\):\s*([0-9.]+)%"
        r".*?eRank:\s*([0-9.]+)"
    )
    for m in pat_val.finditer(txt):
        ep = int(m.group(1))
        ep_val[ep] = {
            "nn_bb": float(m.group(2)),
            "nn_temp6": float(m.group(3)),
            "erank": float(m.group(4)),
        }

    eps_l = sorted(ep_loss.keys())
    eps_v = sorted(ep_val.keys())
    assert len(eps_l) == 200, f"Expected 200 epochs in {log_path}, got {len(eps_l)}"
    loss_arrays = {k: np.array([ep_loss[e][k] for e in eps_l], dtype=np.float64) for k in ("SemG", "Delta", "GeoG", "MAMP", "VIC")}
    val_arrays = {k: np.array([ep_val[e][k] for e in eps_v], dtype=np.float64) for k in ("nn_bb", "nn_temp6", "erank")}
    return np.array(eps_l), loss_arrays, np.array(eps_v), val_arrays


# =====================================================================
# FIGURE 1: main1_training_convergence (RAW UNSMOOTHED 200-EPOCH CURVES)
# =====================================================================
def make_main1():
    ep_l, losses_xsub, ep_v_xsub, val_xsub = parse_raw_v3_log(os.path.join(BASE_DIR, "logs/phase1_v3_14305.log"))
    _, _, ep_v_xset, val_xset = parse_raw_v3_log(os.path.join(BASE_DIR, "logs/phase1_v3_14308.log"))
    _, _, ep_v_z10, val_z10 = parse_raw_v3_log(os.path.join(BASE_DIR, "logs/phase1_v3_14319.log"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.8), dpi=300, gridspec_kw={"wspace": 0.25})

    # --- Panel (a): Raw Unsmoothed Individual Component Losses (X-Sub) ---
    clean_ax(ax1, grid_axis="both")
    ax1.grid(axis="x", color=GRID_COL, linestyle="--", linewidth=0.7, alpha=0.55)

    specs = [
        ("SemG", r"Semantic ($\mathcal{L}_{\mathrm{Sem}}$)", NAVY, "-", 2.4),
        ("Delta", r"Temporal-Delta ($\mathcal{L}_{\mathrm{Delta}}$)", BLUE_MED, "-", 2.3),
        ("GeoG", r"Geometric ($\mathcal{L}_{\mathrm{Geo}}$)", TEAL, "-", 2.4),
        ("MAMP", r"MAMP Velocity ($\mathcal{L}_{\mathrm{MAMP}}$)", NAVY, "--", 2.2),
        ("VIC", r"VICReg ($\mathcal{L}_{\mathrm{VICReg}}$)", SLATE, ":", 2.3),
    ]
    for key, label_base, col, ls, lw in specs:
        arr = losses_xsub[key]
        lbl = f"{label_base}: {arr[0]:.2f} → {arr[-1]:.2f}"
        ax1.plot(ep_l, arr, color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax1.set_title("(a) 200-Epoch Multi-Loss Convergence (X-Sub)", fontsize=14.5, fontweight="bold", pad=12, color=NAVY)
    ax1.set_xlabel("Training Epoch", fontsize=12.5, fontweight="bold", labelpad=6)
    ax1.set_ylabel("Epoch-Mean Loss", fontsize=12.5, fontweight="bold", labelpad=6)
    ax1.set_xlim(1, 202)
    ax1.set_ylim(0.0, 3.65)
    ax1.set_xticks([1, 25, 50, 75, 100, 125, 150, 175, 200])
    ax1.tick_params(labelsize=11.5)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10.8)

    # --- Panel (b): Live Validation 1-NN (Left) & Effective Rank (Right) ---
    clean_ax(ax2, grid_axis="both")
    ax2.grid(axis="x", color=GRID_COL, linestyle="--", linewidth=0.7, alpha=0.55)

    l1, = ax2.plot(
        ep_v_xsub, val_xsub["nn_temp6"], color=NAVY, linestyle="-", linewidth=2.0,
        marker="o", markersize=4.5, markevery=2,
        label=f"X-Sub Val 1-NN ({val_xsub['nn_temp6'][0]:.1f}% → {val_xsub['nn_temp6'][-1]:.1f}%)",
    )
    l2, = ax2.plot(
        ep_v_xset, val_xset["nn_temp6"], color=TEAL, linestyle="-", linewidth=2.0,
        marker="s", markersize=4.5, markevery=2,
        label=f"X-Set Val 1-NN ({val_xset['nn_temp6'][0]:.1f}% → {val_xset['nn_temp6'][-1]:.1f}%)",
    )
    l3, = ax2.plot(
        ep_v_z10, val_z10["nn_temp6"], color=BLUE_MED, linestyle="-", linewidth=1.9,
        marker="^", markersize=4.8, markevery=2,
        label=f"SynSE 110/10 Val 1-NN ({val_z10['nn_temp6'][0]:.1f}% → {val_z10['nn_temp6'][-1]:.1f}%)",
    )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#475569")
    ax2_r.spines["right"].set_linewidth(1.0)

    r1, = ax2_r.plot(
        ep_v_xsub, val_xsub["erank"], color=NAVY, linestyle="--", linewidth=2.2, alpha=0.82,
        label=f"X-Sub eRank ({val_xsub['erank'][0]:.0f} → {val_xsub['erank'][-1]:.0f})",
    )
    r2, = ax2_r.plot(
        ep_v_xset, val_xset["erank"], color=SLATE, linestyle=":", linewidth=2.4, alpha=0.92,
        label=f"X-Set eRank ({val_xset['erank'][0]:.0f} → {val_xset['erank'][-1]:.0f})",
    )

    ax2.set_title("(b) Live Validation 1-NN & Effective Rank", fontsize=14.5, fontweight="bold", pad=12, color=NAVY)
    ax2.set_xlabel("Training Epoch", fontsize=12.5, fontweight="bold", labelpad=6)
    ax2.set_ylabel("Validation 1-NN Accuracy (%)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax2_r.set_ylabel("Effective Rank (eRank)", fontsize=12.5, fontweight="bold", labelpad=8)
    ax2.set_xlim(5, 202)
    ax2.set_ylim(24.0, 44.5)
    ax2_r.set_ylim(15.0, 235.0)
    ax2.set_xticks([5, 25, 50, 75, 100, 125, 150, 175, 200])
    ax2.tick_params(labelsize=11.5)
    ax2_r.tick_params(labelsize=11.5)

    handles = [l1, l2, l3, r1, r2]
    ax2.legend(handles=handles, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10.2)

    save_dual(fig, "main1_training_convergence")


# =====================================================================
# FIGURE 2: main2_linear_probe (2-PANEL SOTA + PER-HEAD FROZEN LP)
# =====================================================================
def make_main2(master: dict):
    xsub_ep100 = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep100_ema"]
    xset_ep100 = master["locked_v3_benchmarks"]["xset_zsl0"]["ep100_ema"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.20})

    # --- Panel (a): Frozen Linear Probe SOTA (NTU-120) ---
    clean_ax(ax1, grid_axis="y")
    methods = [
        "HaLP\nCVPR'23",
        "ActCLR\nCVPR'23",
        "C2VL\nT-MM'24",
        "MAMP\nICCV'23",
        "JMM-TGT\n2025",
        "SKEYES\nFG'26",
        "DS-GTA (Ours)\n0 Labels",
    ]
    xsub_sota = [71.1, 74.3, 76.0, 78.6, 78.2, 79.1, xsub_ep100["bn6144_lp"]]
    xset_sota = [72.2, 75.7, 78.7, 79.1, 78.8, 80.1, xset_ep100["bn6144_lp"]]

    x1 = np.arange(len(methods))
    w1 = 0.34
    w = 0.33
    c1 = [BLUE_LIGHT] * 6 + [NAVY]
    c2 = [BLUE_PALE] * 6 + [TEAL]

    b1 = ax1.bar(x1 - w1 / 2, xsub_sota, w1, color=c1, edgecolor=NAVY, linewidth=0.9, zorder=3)
    b2 = ax1.bar(x1 + w1 / 2, xset_sota, w1, color=c2, edgecolor=NAVY, linewidth=0.9, zorder=3)

    for i, (ba, bb) in enumerate(zip(b1, b2)):
        is_ours = (i == len(methods) - 1)
        fmt = "{:.2f}" if is_ours else "{:.1f}"
        fs = 9.4 if is_ours else 9.5
        fw = "bold"
        ax1.text(ba.get_x() + ba.get_width() / 2 - (0.045 if is_ours else 0.02), ba.get_height() + 0.42,
                 fmt.format(ba.get_height()), ha="center", va="bottom",
                 fontsize=fs, fontweight=fw, color=NAVY if is_ours else "#334155")
        ax1.text(bb.get_x() + bb.get_width() / 2 + (0.045 if is_ours else 0.02), bb.get_height() + 0.42,
                 fmt.format(bb.get_height()), ha="center", va="bottom",
                 fontsize=fs, fontweight=fw, color=TEAL if is_ours else "#475569")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(methods, fontsize=10.3, fontweight="bold")
    ax1.get_xticklabels()[-1].set_color(TEAL)
    ax1.set_ylabel("Linear Probe Top-1 Accuracy (%)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax1.set_ylim(62, 87.8)
    ax1.tick_params(axis="y", labelsize=11.5)
    ax1.set_title("(a) Frozen Linear Probe SOTA (NTU-120)", fontsize=14.5, fontweight="bold", pad=12, color=NAVY)

    h1 = [
        mpatches.Patch(facecolor=BLUE_LIGHT, edgecolor=NAVY, label="Baselines: X-Sub"),
        mpatches.Patch(facecolor=BLUE_PALE, edgecolor=NAVY, label="Baselines: X-Set"),
        mpatches.Patch(facecolor=NAVY, edgecolor=NAVY, label="DS-GTA (Ours): X-Sub"),
        mpatches.Patch(facecolor=TEAL, edgecolor=NAVY, label="DS-GTA (Ours): X-Set"),
    ]
    ax1.legend(handles=h1, loc="upper left", ncol=2, frameon=True,
               facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10.0, columnspacing=1.0)

    # --- Panel (b): Per-Head Frozen Linear Probe (DS-GTA) ---
    clean_ax(ax2, grid_axis="y")
    heads = ["BB\n(Base1024)", "Geo\n(Base1024)", "Sem\n(Base1024)", "Fused\n(Base1024)", "BN1024\n(BB)", "BN6144\n(Temp6)"]
    h_xsub = [
        xsub_ep100["base1024_lp_bb"],
        xsub_ep100["base1024_lp_geo"],
        xsub_ep100["base1024_lp_sem"],
        xsub_ep100["base1024_lp_fused"],
        xsub_ep100["bn1024_lp"],
        xsub_ep100["bn6144_lp"],
    ]
    h_xset = [
        xset_ep100["base1024_lp_bb"],
        xset_ep100["base1024_lp_geo"],
        xset_ep100["base1024_lp_sem"],
        xset_ep100["base1024_lp_fused"],
        xset_ep100["bn1024_lp"],
        xset_ep100["bn6144_lp"],
    ]

    x2 = np.arange(len(heads))
    pb1 = ax2.bar(x2 - w / 2, h_xsub, w, color=NAVY, edgecolor=NAVY, linewidth=0.9, label="X-Sub (EMA)", zorder=3)
    pb2 = ax2.bar(x2 + w / 2, h_xset, w, color=TEAL, edgecolor=NAVY, linewidth=0.9, label="X-Set (EMA)", zorder=3)

    for ba, bb in zip(pb1, pb2):
        ax2.text(ba.get_x() + ba.get_width() / 2 - 0.02, ba.get_height() + 0.5,
                 f"{ba.get_height():.1f}", ha="center", va="bottom",
                 fontsize=10.0, fontweight="bold", color=NAVY)
        ax2.text(bb.get_x() + bb.get_width() / 2 + 0.02, bb.get_height() + 0.5,
                 f"{bb.get_height():.1f}", ha="center", va="bottom",
                 fontsize=10.0, fontweight="bold", color=TEAL)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(heads, fontsize=10.6, fontweight="bold")
    ax2.set_ylabel("Linear Probe Top-1 Accuracy (%)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax2.set_ylim(54, 86.5)
    ax2.tick_params(axis="y", labelsize=11.5)
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10.8)
    ax2.set_title("(b) Per-Head Frozen Linear Probe (DS-GTA)", fontsize=14.5, fontweight="bold", pad=12, color=NAVY)

    save_dual(fig, "main2_linear_probe")


# =====================================================================
# FIGURE 3: main3_synse_zeroshot (2-PANEL 14-METHOD RANKED HORIZONTAL BARS)
# =====================================================================
def make_main3(master: dict):
    z10 = master["locked_v3_benchmarks"]["xsub_zsl10"]["locked_ens14x_cal_ctr"]
    z24 = master["locked_v3_benchmarks"]["xsub_zsl24"]["locked_ens14x_cal_ctr"]
    v3_10 = z10["top1"]
    v3_10_t5 = z10["top5"]
    v3_24 = z24["top1"]
    v3_24_t5 = z24["top5"]

    # Verified 14-method benchmark lists (label, score, group: 'ours'|'sup'|'llm')
    data_110 = [
        ("SkeletonLLM (8B)", 76.05, "llm"),
        ("SCoPLe (Sup.)", 74.53, "sup"),
        ("TDSM (Sup.)", 74.15, "sup"),
        ("PURLS (Sup.)", 71.95, "sup"),
        ("DS-GTA (28.5M, 0-Lbl)", v3_10, "ours"),
        ("InternVL3 (8B)", 67.03, "llm"),
        ("SMIE (Sup.)", 65.74, "sup"),
        ("Qwen2.5-VL (7B)", 63.25, "llm"),
        ("SynSE (Sup.)", 62.69, "sup"),
        ("CADA-VAE (Sup.)", 59.53, "sup"),
        ("ReViSE (Sup.)", 55.04, "sup"),
        ("JPoSE (Sup.)", 51.93, "sup"),
        ("MotionLLM (1B)", 49.80, "llm"),
        ("MotionGPT (1B)", 31.10, "llm"),
    ]
    data_96 = [
        ("SkeletonLLM (8B)", 67.20, "llm"),
        ("TDSM (Sup.)", 65.06, "sup"),
        ("InternVL3 (8B)", 58.33, "llm"),
        ("Qwen2.5-VL (7B)", 56.86, "llm"),
        ("SCoPLe (Sup.)", 52.17, "sup"),
        ("PURLS (Sup.)", 52.01, "sup"),
        ("SMIE (Sup.)", 45.30, "sup"),
        ("DS-GTA (28.5M, 0-Lbl)", v3_24, "ours"),
        ("SynSE (Sup.)", 38.70, "sup"),
        ("CADA-VAE (Sup.)", 35.77, "sup"),
        ("MotionLLM (1B)", 33.62, "llm"),
        ("JPoSE (Sup.)", 32.44, "sup"),
        ("ReViSE (Sup.)", 32.38, "sup"),
        ("MotionGPT (1B)", 20.39, "llm"),
    ]

    # Sort strictly descending
    data_110.sort(key=lambda r: r[1], reverse=True)
    data_96.sort(key=lambda r: r[1], reverse=True)

    cmap = {"ours": TEAL, "sup": BLUE_LIGHT, "llm": NAVY}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.9), dpi=300, gridspec_kw={"wspace": 0.42})

    for ax, rows, title, xmax in [
        (ax1, data_110, f"(a) SynSE 110/10 (N=4,259) — {v3_10_t5:.1f}% Top-5", 89.0),
        (ax2, data_96, f"(b) SynSE 96/24 (N=9,922) — {v3_24_t5:.1f}% Top-5", 80.0),
    ]:
        clean_ax(ax, grid_axis="x")
        y = np.arange(len(rows))[::-1]
        vals = [r[1] for r in rows]
        cols = [cmap[r[2]] for r in rows]
        lbls = [r[0] for r in rows]

        bars = ax.barh(y, vals, height=0.66, color=cols, edgecolor=NAVY, linewidth=0.85, zorder=3)
        for bar, (lbl, val, grp) in zip(bars, rows):
            is_ours = (grp == "ours")
            ax.text(
                bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", ha="left",
                fontsize=11.0 if is_ours else 10.6,
                fontweight="bold" if is_ours else "normal",
                color=TEAL if is_ours else TEXT_COL,
            )

        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=11.2)
        for tick, (_, _, grp) in zip(ax.get_yticklabels(), rows):
            if grp == "ours":
                tick.set_color(TEAL)
                tick.set_fontweight("bold")

        ax.set_xlabel("Top-1 ZSL Accuracy (%)", fontsize=12.5, fontweight="bold", labelpad=6)
        ax.set_xlim(0, xmax)
        ax.tick_params(axis="x", labelsize=11.2)
        ax.set_title(title, fontsize=14.0, fontweight="bold", pad=12, color=NAVY)

    legend_handles = [
        mpatches.Patch(facecolor=TEAL, edgecolor=NAVY, label="DS-GTA (Ours: 28.5M, 0 Labels, Skeleton-Only)"),
        mpatches.Patch(facecolor=BLUE_LIGHT, edgecolor=NAVY, label="Seen-Class Supervised Skeleton Alignment"),
        mpatches.Patch(facecolor=NAVY, edgecolor=NAVY, label="1B–8B LLM / Rendered-Skeleton MLLMs"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.52, -0.05),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=11.2,
    )

    save_dual(fig, "main3_synse_zeroshot")


# =====================================================================
# FIGURE 4: main4_zsl120_and_retrieval (2-PANEL SLIDE 13 LAYOUT)
# =====================================================================
def make_main4(master: dict):
    exp_120 = master["frozen_rgb_siglip_large_visual_expert"]["xsub_120way"]["ens14x_cal_alpha1"]
    v3_xsub_zsl = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep150_best_val_ema"]["zsl120_ens14x_cal_alpha1_ctr_text"]
    v3_all_zsl = master["locked_v3_benchmarks"]["all_zsl0"]["ep100_ema"]["transductive_zsl120_ens14x_cal_ctr"]

    xsub_ep100 = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep100_ema"]
    all_ep200 = master["locked_v3_benchmarks"]["all_zsl0"]["ep200_latest_ema"]
    # Exact Ind. Sem Skel->RGB from logs/eval_v3_xsub_phaseC.log (Ep 100 EMA, line 113)
    ind_sem_t1, ind_sem_t10 = 6.51, 23.48

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.9), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.22})

    # --- Panel (a): 120-Way Open-Vocabulary ZSL (Calibrated, N=51,108) ---
    clean_ax(ax1, grid_axis="y")
    g1 = [
        "Random\nChance",
        "Frozen RGB\nSigLIP-L Expert",
        "DS-GTA (Ours)\nStrict Inductive",
        "DS-GTA (Ours)\nFull-Corpus",
    ]
    t1_a = [0.83, exp_120["ctr_top1"], v3_xsub_zsl["top1"], v3_all_zsl["top1"]]
    t5_a = [4.17, exp_120["ctr_top5"], v3_xsub_zsl["top5"], v3_all_zsl["top5"]]

    c_t1 = [GRAY_DARK, BLUE_LIGHT, NAVY, NAVY]
    c_t5 = [GRAY_LIGHT, BLUE_PALE, TEAL, TEAL]

    x1 = np.arange(len(g1))
    w1 = 0.34
    ba1 = ax1.bar(x1 - w1 / 2, t1_a, w1, color=c_t1, edgecolor=NAVY, linewidth=0.9, zorder=3)
    ba5 = ax1.bar(x1 + w1 / 2, t5_a, w1, color=c_t5, edgecolor=NAVY, linewidth=0.9, zorder=3)

    for i, (b1, b5) in enumerate(zip(ba1, ba5)):
        is_ours = (i >= 2)
        ax1.text(b1.get_x() + b1.get_width() / 2 - 0.035, b1.get_height() + 1.0,
                 f"{b1.get_height():.2f}%", ha="center", va="bottom",
                 fontsize=10.2, fontweight="bold" if is_ours else "normal",
                 color=NAVY if is_ours else "#334155")
        ax1.text(b5.get_x() + b5.get_width() / 2 + 0.025, b5.get_height() + 1.0,
                 f"{b5.get_height():.2f}%", ha="center", va="bottom",
                 fontsize=10.2, fontweight="bold" if is_ours else "normal",
                 color=TEAL if is_ours else "#475569")

    ax1.set_xticks(x1)
    ax1.set_xticklabels(g1, fontsize=11.0, fontweight="bold")
    ax1.get_xticklabels()[2].set_color(NAVY)
    ax1.get_xticklabels()[3].set_color(NAVY)
    ax1.set_ylabel("120-Class Zero-Shot Accuracy (%)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax1.set_ylim(0, 72.5)
    ax1.tick_params(axis="y", labelsize=11.5)
    ax1.set_title("(a) 120-Way Open-Vocabulary ZSL (N=51,108, 0 Labels, Calibrated)", fontsize=13.5, fontweight="bold", pad=12, color=NAVY)

    h_a = [
        mpatches.Patch(facecolor=NAVY, edgecolor=NAVY, label="Top-1 (%)"),
        mpatches.Patch(facecolor=TEAL, edgecolor=NAVY, label="Top-5 (%)"),
    ]
    ax1.legend(handles=h_a, loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=11.0)

    # --- Panel (b): Bidirectional Skeleton <-> RGB Retrieval ---
    clean_ax(ax2, grid_axis="y")
    g2 = [
        "Ind. Geo\n(QB-Norm)\nSkel → RGB",
        "Ind. Geo\n(QB-Norm)\nRGB → Skel",
        "Ind. Sem\nSkel → RGB\n(51.1k)",
        "Full Geo\nSkel → RGB\n(114.5k)",
        "Full Fused\nSkel → RGB\n(114.5k)",
    ]
    r_t1 = [
        xsub_ep100["geo_retrieval_inductive_qbnorm_s2r"]["top1"],
        xsub_ep100["geo_retrieval_inductive_qbnorm_r2s"]["top1"],
        ind_sem_t1,
        all_ep200["geo_s2r"]["top1"],
        all_ep200["fused_s2r"]["top1"],
    ]
    r_t10 = [
        xsub_ep100["geo_retrieval_inductive_qbnorm_s2r"]["top10"],
        xsub_ep100["geo_retrieval_inductive_qbnorm_r2s"]["top10"],
        ind_sem_t10,
        all_ep200["geo_s2r"]["top10"],
        all_ep200["fused_s2r"]["top10"],
    ]

    x2 = np.arange(len(g2))
    w2 = 0.34
    bb1 = ax2.bar(x2 - w2 / 2, r_t1, w2, color=NAVY, edgecolor=NAVY, linewidth=0.9, label="Top-1 (%)", zorder=3)
    bb10 = ax2.bar(x2 + w2 / 2, r_t10, w2, color=TEAL, edgecolor=NAVY, linewidth=0.9, label="Top-10 (%)", zorder=3)

    for b1, b10 in zip(bb1, bb10):
        ax2.text(b1.get_x() + b1.get_width() / 2 - 0.04, b1.get_height() + 1.4,
                 f"{b1.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=9.9, fontweight="bold", color=NAVY)
        ax2.text(b10.get_x() + b10.get_width() / 2 + 0.03, b10.get_height() + 1.4,
                 f"{b10.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=9.9, fontweight="bold", color=TEAL)

    ax2.axvline(2.5, color="#64748B", linestyle="--", linewidth=1.3, zorder=2)
    ax2.text(1.0, 124.0, "Strict Inductive (Unseen)", ha="center", va="top", fontsize=11.5, fontweight="bold", color=NAVY)
    ax2.text(3.5, 124.0, "Full-Corpus Capacity", ha="center", va="top", fontsize=11.5, fontweight="bold", color=NAVY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(g2, fontsize=10.2, fontweight="bold")
    ax2.set_ylabel("Retrieval Recall (%)", fontsize=12.5, fontweight="bold", labelpad=6)
    ax2.set_ylim(0, 129)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.tick_params(axis="y", labelsize=11.5)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.28, 0.90), ncol=2, frameon=True,
               facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=10.5, columnspacing=1.0)
    ax2.set_title("(b) Bidirectional Skeleton ↔ RGB Retrieval", fontsize=14.0, fontweight="bold", pad=12, color=NAVY)

    save_dual(fig, "main4_zsl120_and_retrieval")


def main():
    apply_style()
    with open(MASTER_JSON, "r", encoding="utf-8") as f:
        master = json.load(f)

    make_main1()
    make_main2(master)
    make_main3(master)
    make_main4(master)
    print("[*] All 4 unified AROB 2027 main charts generated cleanly (ZERO smoothing).")


if __name__ == "__main__":
    main()
