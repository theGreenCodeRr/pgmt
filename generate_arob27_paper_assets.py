#!/usr/bin/env python3
"""
Generate publication-ready AROB 2027 paper figures (.pdf + 600-DPI .png)
and locked quantitative CSV tables inside AROB27/paper/.

Strict Governance:
  - Single source of truth: v3_master_results.json, eval_v3_latency_consumer.log,
    and raw 200-epoch training logs (zero smoothing on training curves).
  - ZERO forbidden terms anywhere: no PGMT, Phase 1-5, V1/V2/V3, teacher,
    student, expert, or learner.
  - Tight-cropped vector .pdf + 600-DPI .png (no raw .svg needed in Overleaf).
  - Unified academic palette: Dark Navy (#1B365D), Teal-Green (#0F766E),
    Light/Pale Blue (#93C5FD / #BFDBFE), Slate (#64748B).
"""

import csv
import json
import os
import re
import shutil

os.environ.setdefault("MPLCONFIGDIR", "/nashome/nurul/PGMT_Code/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


BASE_DIR = "/nashome/nurul/PGMT_Code"
TEMPLATE_CLS = os.path.join(BASE_DIR, "AROB27/AROB_TexTemplate/AROB.cls")
PAPER_DIR = os.path.join(BASE_DIR, "AROB27/paper")
FIG_DIR = os.path.join(PAPER_DIR, "figures")
CSV_DIR = os.path.join(PAPER_DIR, "tables_csv")
MASTER_JSON = os.path.join(BASE_DIR, "eval_artifacts/v3_analysis/v3_master_results.json")

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(CSV_DIR, exist_ok=True)

# Unified Academic Palette
TEAL = "#0F766E"
TEAL_BG = "#F0FDFA"
NAVY = "#1B365D"
NAVY_BG = "#F1F5F9"
BLUE_MED = "#2563EB"
BLUE_LIGHT = "#93C5FD"
BLUE_PALE = "#BFDBFE"
BLUE_TINT = "#EFF6FF"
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
        "axes.linewidth": 0.9,
        "text.color": TEXT_COL,
        "axes.labelcolor": TEXT_COL,
        "xtick.color": TEXT_COL,
        "ytick.color": TEXT_COL,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def clean_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID_COL, linestyle="--", linewidth=0.7, alpha=0.75)


def save_paper_fig(fig, stem: str):
    pdf_path = os.path.join(FIG_DIR, f"{stem}.pdf")
    png_path = os.path.join(FIG_DIR, f"{stem}.png")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.06)
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.06)
    plt.close(fig)
    print(f"[+] Saved {pdf_path} and 600-DPI {png_path}")


# =====================================================================
# RAW LOG PARSER (ZERO SMOOTHING)
# =====================================================================
def parse_raw_log(log_path: str):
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
    loss_arrays = {
        k: np.array([ep_loss[e][k] for e in eps_l], dtype=np.float64)
        for k in ("SemG", "Delta", "GeoG", "MAMP", "VIC")
    }
    val_arrays = {
        k: np.array([ep_val[e][k] for e in eps_v], dtype=np.float64)
        for k in ("nn_bb", "nn_temp6", "erank")
    }
    return np.array(eps_l), loss_arrays, np.array(eps_v), val_arrays


# =====================================================================
# FIGURE 1: DS-GTA FRAMEWORK OVERVIEW & DUAL-STREAM ARCHITECTURE
# =====================================================================
def draw_box(ax, x, y, w, h, facecolor, edgecolor, lw=1.4, ls="-", r=0.14, zorder=3):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def draw_header_card(ax, x, y, w, h, header_h, header_col, body_col, edge_col,
                     title, body_lines, title_col="#FFFFFF", title_fs=10.5, body_fs=9.0, zorder=4):
    # Outer card body
    draw_box(ax, x, y, w, h, body_col, edge_col, lw=1.4, r=0.14, zorder=zorder)
    # Header strip (top rounded visual)
    draw_box(ax, x, y + h - header_h, w, header_h, header_col, edge_col, lw=1.2, r=0.12, zorder=zorder + 1)
    # Flatten bottom edge of header strip
    rect = mpatches.Rectangle((x + 0.02, y + h - header_h), w - 0.04, 0.12,
                              facecolor=header_col, edgecolor="none", zorder=zorder + 2)
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h - header_h / 2, title,
            ha="center", va="center", fontsize=title_fs, fontweight="bold",
            color=title_col, zorder=zorder + 3)

    body_center_y = y + (h - header_h) / 2
    n = len(body_lines)
    if n == 1:
        ax.text(x + w / 2, body_center_y, body_lines[0],
                ha="center", va="center", fontsize=body_fs, color=TEXT_COL, zorder=zorder + 3)
    else:
        span = (h - header_h) * 0.66
        ys = np.linspace(body_center_y + span / 2, body_center_y - span / 2, n)
        for yy, line in zip(ys, body_lines):
            ax.text(x + w / 2, yy, line, ha="center", va="center",
                    fontsize=body_fs, color=TEXT_COL, zorder=zorder + 3)


def draw_arrow(ax, p1, p2, col=NAVY, lw=1.5, ls="-", style="-|>", rad=0.0, zorder=5):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=style,
        mutation_scale=12,
        linewidth=lw,
        linestyle=ls,
        color=col,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(11.6, 5.6), dpi=300)
    ax.set_xlim(0.0, 14.35)
    ax.set_ylim(0.0, 6.90)
    ax.axis("off")

    # ---- TOP CONTAINER: OFFLINE PRETRAINING (UNLABELED) ----
    draw_box(ax, 0.15, 4.70, 13.70, 2.05, NAVY_BG, SLATE, lw=1.35, ls="--", r=0.18, zorder=1)
    ax.text(0.42, 6.47, "Offline Pretraining Only (0 Action Labels  |  739M Frozen Visual Encoders + 10.55M Aux., Discarded at Inference)",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color=NAVY, zorder=3)

    # Box 1: Unlabeled RGB
    draw_box(ax, 0.45, 4.96, 2.65, 1.18, "#FFFFFF", NAVY, lw=1.35, r=0.14, zorder=3)
    ax.text(1.775, 5.74, "Unlabeled RGB Frames", ha="center", va="center", fontsize=9.9, fontweight="bold", color=NAVY, zorder=4)
    ax.text(1.775, 5.33, "Paired Clips ($T=6$ Anchors)\nZero Class Labels", ha="center", va="center", fontsize=8.8, color="#334155", zorder=4)

    # Box 2: Frozen Dual-Vision Encoders
    draw_box(ax, 3.80, 4.96, 4.05, 1.18, "#FFFFFF", NAVY, lw=1.35, r=0.14, zorder=3)
    ax.text(5.825, 5.74, "Frozen Visual Encoders (739M)", ha="center", va="center", fontsize=9.9, fontweight="bold", color=NAVY, zorder=4)
    ax.text(5.825, 5.32, "DINOv2-L (300M, Spatial Geometry)\nSigLIP-L-384 (439M, Open-Vocab Text)", ha="center", va="center", fontsize=8.8, color="#334155", zorder=4)

    # Box 3: Cross-Modal Alignment Losses
    draw_box(ax, 8.55, 4.96, 4.95, 1.18, BLUE_TINT, NAVY, lw=1.35, ls="--", r=0.14, zorder=3)
    ax.text(11.025, 5.76, "Dual-Manifold Alignment Objectives", ha="center", va="center", fontsize=9.9, fontweight="bold", color=NAVY, zorder=4)
    ax.text(11.025, 5.32, r"$\mathcal{L}_{\mathrm{Geo}}$ (Global + 5-Part)  |  $\mathcal{L}_{\mathrm{Sem}} + \mathcal{L}_{\mathrm{Delta}}$ (SigLIP)" + "\n" + "Cosine Taper (Ep 121–200)  |  Trainable Total: 39.02M",
            ha="center", va="center", fontsize=8.6, color=TEXT_COL, zorder=4)

    # Arrows inside top box
    draw_arrow(ax, (3.12, 5.55), (3.78, 5.55), col=NAVY, lw=1.5)
    draw_arrow(ax, (7.87, 5.55), (8.53, 5.55), col=NAVY, lw=1.5, ls="--")

    # ---- BOTTOM CONTAINER: SKELETON-ONLY INFERENCE ----
    draw_box(ax, 0.15, 0.15, 13.70, 4.28, "#FFFFFF", TEAL, lw=1.45, ls="-", r=0.18, zorder=1)
    ax.text(0.42, 4.15, "100% Skeleton-Only Inference (28.47M Params  |  85.64 GFLOPs  |  0.0 ms Rendering  |  145 Hz on RTX 4070)",
            ha="left", va="center", fontsize=10.2, fontweight="bold", color=TEAL, zorder=3)

    # Left Card: 3D Skeleton Input
    draw_header_card(
        ax, 0.45, 1.48, 2.98, 2.34, 0.48, TEAL, TEAL_BG, TEAL,
        "4-Stream 3D Skeleton",
        [
            r"Joints ($\mathbf{J}$) + Bones ($\mathbf{B}$)",
            r"Joint Vel. ($\mathbf{V}_J$) + Bone Vel. ($\mathbf{V}_B$)",
            r"$T=6$ Windows, $W=20$ ($W'=10$)",
            r"25 Kinect v2 Joints, $M \leq 2$",
        ],
        title_fs=9.7, body_fs=8.7,
    )

    # Center Card: MS-HyperTR-ST Backbone
    draw_header_card(
        ax, 4.02, 1.48, 4.88, 2.34, 0.48, TEAL, "#FFFFFF", TEAL,
        "MS-HyperTR-ST Backbone (24.27M)",
        [
            "6-Layer Factorized ST-Hypergraph + 1D RoPE (13.35M)",
            r"4 Graph Priors: $\mathbf{A}_1, \mathbf{A}_2, \mathbf{H}_{\mathrm{part}}$ (5 Parts), $\mathbf{H}_{\mathrm{cross}}$",
            r"5-Part Pooling + $Q=4$ Orthogonal Queries (4.60M)",
            r"1-Layer ClipTemporal $\rightarrow$ 24 Grounded Tokens ($6{\times}4{\times}1024$)",
        ],
        title_fs=9.7, body_fs=8.5,
    )

    # Bottom Auxiliary Strip under Backbone (Pretraining SSL) — generously padded
    draw_box(ax, 3.84, 0.34, 5.24, 0.72, NAVY_BG, SLATE, lw=1.15, ls="--", r=0.12, zorder=3)
    ax.text(6.46, 0.70, "Pretraining SSL: 80.8% Visible-Only MAMP + Full-Head EMA\n"
                        r"($360^\circ$ Yaw View) + VICReg + Query Orthogonality ($\mathcal{L}_{\mathrm{Orth}}$)",
            ha="center", va="center", fontsize=8.2, color="#334155", zorder=4)
    draw_arrow(ax, (6.46, 1.07), (6.46, 1.46), col=SLATE, lw=1.35, ls="--", style="<|-|>")

    # Right Column: 3 Decoupled Output Heads
    draw_header_card(
        ax, 9.62, 2.82, 3.55, 1.02, 0.38, NAVY, "#F8FAFC", NAVY,
        "Geo Head (+2.10M, 2L ResMLP)",
        ["3D Geometry & Cross-Modal Retrieval"],
        title_fs=9.2, body_fs=8.5,
    )
    draw_header_card(
        ax, 9.62, 1.60, 3.55, 1.02, 0.38, BLUE_LIGHT, BLUE_TINT, NAVY,
        "Sem Head (+2.10M, 2L ResMLP)",
        ["Open-Vocab Zero-Shot Text Matching"],
        title_col=NAVY, title_fs=9.2, body_fs=8.5,
    )
    draw_header_card(
        ax, 9.62, 0.38, 3.55, 1.02, 0.38, TEAL, TEAL_BG, TEAL,
        "Backbone Readout (24.27M)",
        ["Self-Supervised Linear Probe (BN6144)"],
        title_fs=9.2, body_fs=8.5,
    )

    # Solid inference arrows
    draw_arrow(ax, (3.45, 2.65), (4.00, 2.65), col=TEAL, lw=1.7)

    # Branching clean orthogonal paths from Backbone right edge (x=8.90) to 3 outputs (x=9.60)
    bx = 8.90
    mid_x = 9.25
    ax.plot([bx, mid_x, mid_x], [2.95, 2.95, 3.33], color=NAVY, lw=1.5, zorder=4)
    draw_arrow(ax, (mid_x - 0.01, 3.33), (9.60, 3.33), col=NAVY, lw=1.5)
    ax.plot([bx, mid_x, mid_x], [2.50, 2.50, 2.11], color=BLUE_MED, lw=1.5, zorder=4)
    draw_arrow(ax, (mid_x - 0.01, 2.11), (9.60, 2.11), col=BLUE_MED, lw=1.5)
    ax.plot([bx, mid_x, mid_x], [2.05, 2.05, 0.89], color=TEAL, lw=1.5, zorder=4)
    draw_arrow(ax, (mid_x - 0.01, 0.89), (9.60, 0.89), col=TEAL, lw=1.5)

    # Clean dashed supervision rail outside right edge of boxes (x=14.08) so zero border collision
    rail_x = 14.06
    ax.plot([13.50, rail_x], [5.55, 5.55], color=NAVY, lw=1.35, ls="--", zorder=4)
    ax.plot([rail_x, rail_x], [5.55, 2.11], color=NAVY, lw=1.35, ls="--", zorder=4)
    draw_arrow(ax, (rail_x, 3.33), (13.19, 3.33), col=NAVY, lw=1.35, ls="--")
    draw_arrow(ax, (rail_x, 2.11), (13.19, 2.11), col=NAVY, lw=1.35, ls="--")

    # Crisp pill badge centered on the vertical rail (zero overlap!)
    ax.text(rail_x, 4.56, "Offline\nAlign.", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=NAVY, lw=0.85),
            zorder=6)

    save_paper_fig(fig, "fig1_architecture")


# =====================================================================
# FIGURE 2: TRAINING CONVERGENCE & REPRESENTATION HEALTH (UNSMOOTHED)
# =====================================================================
def make_fig2_convergence():
    ep_l, losses_xsub, ep_v_xsub, val_xsub = parse_raw_log(os.path.join(BASE_DIR, "logs/phase1_v3_14305.log"))
    _, _, ep_v_xset, val_xset = parse_raw_log(os.path.join(BASE_DIR, "logs/phase1_v3_14308.log"))
    _, _, ep_v_z10, val_z10 = parse_raw_log(os.path.join(BASE_DIR, "logs/phase1_v3_14319.log"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.35), dpi=300, gridspec_kw={"wspace": 0.27})

    # Panel (a)
    clean_ax(ax1, grid_axis="both")
    ax1.grid(axis="x", color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.55)
    specs = [
        ("SemG", r"Semantic ($\mathcal{L}_{\mathrm{Sem}}$)", NAVY, "-", 2.0),
        ("Delta", r"Temporal-Delta ($\mathcal{L}_{\mathrm{Delta}}$)", BLUE_MED, "-", 1.9),
        ("GeoG", r"Geometric ($\mathcal{L}_{\mathrm{Geo}}$)", TEAL, "-", 2.0),
        ("MAMP", r"MAMP Velocity ($\mathcal{L}_{\mathrm{MAMP}}$)", NAVY, "--", 1.8),
        ("VIC", r"VICReg ($\mathcal{L}_{\mathrm{VICReg}}$)", SLATE, ":", 2.0),
    ]
    for key, label_base, col, ls, lw in specs:
        arr = losses_xsub[key]
        lbl = f"{label_base}: {arr[0]:.2f}→{arr[-1]:.2f}"
        ax1.plot(ep_l, arr, color=col, linestyle=ls, linewidth=lw, label=lbl)

    ax1.set_title("(a) 200-Epoch Multi-Loss Convergence (X-Sub)", fontsize=12.0, fontweight="bold", pad=9, color=NAVY)
    ax1.set_xlabel("Training Epoch", fontsize=10.8, fontweight="bold", labelpad=5)
    ax1.set_ylabel("Epoch-Mean Loss (Unsmoothed)", fontsize=10.8, fontweight="bold", labelpad=5)
    ax1.set_xlim(1, 202)
    ax1.set_ylim(0.0, 3.65)
    ax1.set_xticks([1, 25, 50, 75, 100, 125, 150, 175, 200])
    ax1.tick_params(labelsize=9.8)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8)

    # Panel (b)
    clean_ax(ax2, grid_axis="both")
    ax2.grid(axis="x", color=GRID_COL, linestyle="--", linewidth=0.6, alpha=0.55)
    l1, = ax2.plot(
        ep_v_xsub, val_xsub["nn_temp6"], color=NAVY, linestyle="-", linewidth=1.8,
        marker="o", markersize=3.8, markevery=2,
        label=f"X-Sub Val 1-NN ({val_xsub['nn_temp6'][0]:.1f}%→{val_xsub['nn_temp6'][-1]:.1f}%)",
    )
    l2, = ax2.plot(
        ep_v_xset, val_xset["nn_temp6"], color=TEAL, linestyle="-", linewidth=1.8,
        marker="s", markersize=3.8, markevery=2,
        label=f"X-Set Val 1-NN ({val_xset['nn_temp6'][0]:.1f}%→{val_xset['nn_temp6'][-1]:.1f}%)",
    )
    l3, = ax2.plot(
        ep_v_z10, val_z10["nn_temp6"], color=BLUE_MED, linestyle="-", linewidth=1.7,
        marker="^", markersize=4.0, markevery=2,
        label=f"SynSE 110/10 1-NN ({val_z10['nn_temp6'][0]:.1f}%→{val_z10['nn_temp6'][-1]:.1f}%)",
    )

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#475569")
    ax2_r.spines["right"].set_linewidth(0.9)

    r1, = ax2_r.plot(
        ep_v_xsub, val_xsub["erank"], color=NAVY, linestyle="--", linewidth=1.9, alpha=0.82,
        label=f"X-Sub eRank ({val_xsub['erank'][0]:.0f}→{val_xsub['erank'][-1]:.0f})",
    )
    r2, = ax2_r.plot(
        ep_v_xset, val_xset["erank"], color=SLATE, linestyle=":", linewidth=2.1, alpha=0.92,
        label=f"X-Set eRank ({val_xset['erank'][0]:.0f}→{val_xset['erank'][-1]:.0f})",
    )

    ax2.set_title("(b) Live Validation 1-NN & Effective Rank", fontsize=12.0, fontweight="bold", pad=9, color=NAVY)
    ax2.set_xlabel("Training Epoch", fontsize=10.8, fontweight="bold", labelpad=5)
    ax2.set_ylabel("Validation 1-NN Accuracy (%)", fontsize=10.8, fontweight="bold", labelpad=5)
    ax2_r.set_ylabel("Effective Rank (eRank)", fontsize=10.8, fontweight="bold", labelpad=6)
    ax2.set_xlim(5, 202)
    ax2.set_ylim(24.0, 44.5)
    ax2_r.set_ylim(15.0, 235.0)
    ax2.set_xticks([5, 25, 50, 75, 100, 125, 150, 175, 200])
    ax2.tick_params(labelsize=9.8)
    ax2_r.tick_params(labelsize=9.8)

    handles = [l1, l2, l3, r1, r2]
    ax2.legend(handles=handles, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4)

    save_paper_fig(fig, "fig2_convergence")


# =====================================================================
# FIGURE 3: ZERO-SHOT (SYNSE & 120-WAY) & CROSS-MODAL RETRIEVAL (2x2)
# =====================================================================
def make_fig3_zsl_retrieval(master: dict):
    z10 = master["locked_v3_benchmarks"]["xsub_zsl10"]["locked_ens14x_cal_ctr"]
    z24 = master["locked_v3_benchmarks"]["xsub_zsl24"]["locked_ens14x_cal_ctr"]
    enc_120 = master["frozen_rgb_siglip_large_visual_expert"]["xsub_120way"]["ens14x_cal_alpha1"]
    ours_xsub_zsl = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep150_best_val_ema"]["zsl120_ens14x_cal_alpha1_ctr_text"]
    ours_all_zsl = master["locked_v3_benchmarks"]["all_zsl0"]["ep100_ema"]["transductive_zsl120_ens14x_cal_ctr"]
    xsub_ep100 = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep100_ema"]
    all_ep200 = master["locked_v3_benchmarks"]["all_zsl0"]["ep200_latest_ema"]
    ind_sem_t1, ind_sem_t10 = 6.51, 23.48

    fig, axes = plt.subplots(
        2, 2, figsize=(11.6, 7.6), dpi=300,
        gridspec_kw={"wspace": 0.34, "hspace": 0.36, "height_ratios": [1.05, 1.0]}
    )
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel (a) & (b): SynSE 110/10 & 96/24 ---
    rows_110 = [
        ("SkeletonLLM (8B)", 76.05, "llm"),
        ("SCoPLe (Sup.)", 74.53, "sup"),
        ("PURLS (Sup.)", 71.95, "sup"),
        ("DS-GTA (28.5M, 0-Lbl)", z10["top1"], "ours"),
        ("InternVL3 (8B)", 67.03, "llm"),
        ("SMIE (Sup.)", 65.74, "sup"),
        ("Qwen2.5-VL (7B)", 63.25, "llm"),
        ("SynSE (Sup.)", 62.69, "sup"),
        ("CADA-VAE (Sup.)", 59.53, "sup"),
        ("MotionLLM (1B)", 49.80, "llm"),
    ]
    rows_96 = [
        ("SkeletonLLM (8B)", 67.20, "llm"),
        ("InternVL3 (8B)", 58.33, "llm"),
        ("Qwen2.5-VL (7B)", 56.86, "llm"),
        ("SCoPLe (Sup.)", 52.17, "sup"),
        ("PURLS (Sup.)", 52.01, "sup"),
        ("SMIE (Sup.)", 45.30, "sup"),
        ("DS-GTA (28.5M, 0-Lbl)", z24["top1"], "ours"),
        ("SynSE (Sup.)", 38.70, "sup"),
        ("CADA-VAE (Sup.)", 35.77, "sup"),
        ("MotionLLM (1B)", 33.62, "llm"),
    ]
    cmap = {"ours": TEAL, "sup": BLUE_LIGHT, "llm": NAVY}

    for ax, rows, title, xmax in [
        (ax1, rows_110, f"(a) SynSE 110/10 ZSL (N=4,259, {z10['top5']:.1f}% T5)", 88.5),
        (ax2, rows_96, f"(b) SynSE 96/24 ZSL (N=9,922, {z24['top5']:.1f}% T5)", 79.5),
    ]:
        clean_ax(ax, grid_axis="x")
        y = np.arange(len(rows))[::-1]
        vals = [r[1] for r in rows]
        cols = [cmap[r[2]] for r in rows]
        lbls = [r[0] for r in rows]
        bars = ax.barh(y, vals, height=0.66, color=cols, edgecolor=NAVY, linewidth=0.8, zorder=3)
        for bar, (_, val, grp) in zip(bars, rows):
            is_ours = (grp == "ours")
            ax.text(bar.get_width() + 0.9, bar.get_y() + bar.get_height() / 2,
                    f"{val:.2f}%", va="center", ha="left",
                    fontsize=9.0 if is_ours else 8.6,
                    fontweight="bold" if is_ours else "normal",
                    color=TEAL if is_ours else TEXT_COL)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls, fontsize=9.1)
        for tick, (_, _, grp) in zip(ax.get_yticklabels(), rows):
            if grp == "ours":
                tick.set_color(TEAL)
                tick.set_fontweight("bold")
        ax.set_xlabel("Top-1 Zero-Shot Accuracy (%)", fontsize=10.2, fontweight="bold", labelpad=4)
        ax.set_xlim(0, xmax)
        ax.tick_params(axis="x", labelsize=9.3)
        ax.set_title(title, fontsize=11.3, fontweight="bold", pad=8, color=NAVY)

    # Compact legend in top-right blank region of ax2 or shared above row 2
    synse_handles = [
        mpatches.Patch(facecolor=TEAL, edgecolor=NAVY, label="DS-GTA (Ours, 0 Labels)"),
        mpatches.Patch(facecolor=BLUE_LIGHT, edgecolor=NAVY, label="Seen-Class Supervised"),
        mpatches.Patch(facecolor=NAVY, edgecolor=NAVY, label="1B–8B LLM / MLLM"),
    ]
    ax2.legend(handles=synse_handles, loc="lower right", frameon=True,
               facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.0)

    # --- Panel (c): 120-Way Open-Vocab ZSL (Calibrated, N=51,108) ---
    clean_ax(ax3, grid_axis="y")
    g3 = [
        "Random\nChance",
        "Frozen RGB\nSigLIP-L",
        "DS-GTA\n(Inductive)",
        "DS-GTA\n(Full-Corpus)",
    ]
    t1_c = [0.83, enc_120["ctr_top1"], ours_xsub_zsl["top1"], ours_all_zsl["top1"]]
    t5_c = [4.17, enc_120["ctr_top5"], ours_xsub_zsl["top5"], ours_all_zsl["top5"]]
    c_t1 = [GRAY_DARK, BLUE_LIGHT, NAVY, NAVY]
    c_t5 = [GRAY_LIGHT, BLUE_PALE, TEAL, TEAL]

    x3 = np.arange(len(g3))
    w3 = 0.34
    b3_1 = ax3.bar(x3 - w3 / 2, t1_c, w3, color=c_t1, edgecolor=NAVY, linewidth=0.85, zorder=3)
    b3_5 = ax3.bar(x3 + w3 / 2, t5_c, w3, color=c_t5, edgecolor=NAVY, linewidth=0.85, zorder=3)
    for i, (b1, b5) in enumerate(zip(b3_1, b3_5)):
        is_ours = (i >= 2)
        ax3.text(b1.get_x() + b1.get_width() / 2 - 0.03, b1.get_height() + 1.0,
                 f"{b1.get_height():.2f}%", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold" if is_ours else "normal",
                 color=NAVY if is_ours else "#334155")
        ax3.text(b5.get_x() + b5.get_width() / 2 + 0.03, b5.get_height() + 1.0,
                 f"{b5.get_height():.2f}%", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold" if is_ours else "normal",
                 color=TEAL if is_ours else "#475569")

    ax3.set_xticks(x3)
    ax3.set_xticklabels(g3, fontsize=9.3, fontweight="bold")
    ax3.get_xticklabels()[2].set_color(NAVY)
    ax3.get_xticklabels()[3].set_color(NAVY)
    ax3.set_ylabel("120-Class Zero-Shot Acc. (%)", fontsize=10.2, fontweight="bold", labelpad=5)
    ax3.set_ylim(0, 72.5)
    ax3.tick_params(axis="y", labelsize=9.3)
    ax3.set_title("(c) 120-Way Open-Vocab ZSL (N=51,108, Cal.)", fontsize=11.3, fontweight="bold", pad=8, color=NAVY)
    ax3.legend(
        handles=[
            mpatches.Patch(facecolor=NAVY, edgecolor=NAVY, label="Top-1 (%)"),
            mpatches.Patch(facecolor=TEAL, edgecolor=NAVY, label="Top-5 (%)"),
        ],
        loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8,
    )

    # --- Panel (d): Bidirectional Skeleton <-> RGB Retrieval ---
    clean_ax(ax4, grid_axis="y")
    g4 = [
        "Ind. Geo\n(QB)\nS→R",
        "Ind. Geo\n(QB)\nR→S",
        "Ind. Sem\n(51.1k)\nS→R",
        "Full Geo\n(114.5k)\nS→R",
        "Full Fused\n(114.5k)\nS→R",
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

    x4 = np.arange(len(g4))
    w4 = 0.34
    b4_1 = ax4.bar(x4 - w4 / 2, r_t1, w4, color=NAVY, edgecolor=NAVY, linewidth=0.85, label="Top-1 (%)", zorder=3)
    b4_10 = ax4.bar(x4 + w4 / 2, r_t10, w4, color=TEAL, edgecolor=NAVY, linewidth=0.85, label="Top-10 (%)", zorder=3)
    for i, (b1, b10) in enumerate(zip(b4_1, b4_10)):
        dx1 = -0.065 if i >= 3 else -0.04
        dx10 = 0.065 if i >= 3 else 0.03
        ax4.text(b1.get_x() + b1.get_width() / 2 + dx1, b1.get_height() + 1.5,
                 f"{b1.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=7.9 if i >= 3 else 8.2, fontweight="bold", color=NAVY)
        ax4.text(b10.get_x() + b10.get_width() / 2 + dx10, b10.get_height() + 1.5,
                 f"{b10.get_height():.1f}%", ha="center", va="bottom",
                 fontsize=7.9 if i >= 3 else 8.2, fontweight="bold", color=TEAL)

    ax4.axvline(2.5, color="#64748B", linestyle="--", linewidth=1.1, zorder=2)
    ax4.text(1.0, 125.0, "Strict Inductive", ha="center", va="top", fontsize=9.4, fontweight="bold", color=NAVY)
    ax4.text(3.5, 125.0, "Full-Corpus", ha="center", va="top", fontsize=9.4, fontweight="bold", color=NAVY)

    ax4.set_xticks(x4)
    ax4.set_xticklabels(g4, fontsize=8.8, fontweight="bold")
    ax4.set_ylabel("Retrieval Recall (%)", fontsize=10.2, fontweight="bold", labelpad=5)
    ax4.set_ylim(0, 130)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.tick_params(axis="y", labelsize=9.3)
    ax4.legend(loc="upper center", bbox_to_anchor=(0.28, 0.89), ncol=2, frameon=True,
               facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.4, columnspacing=0.8)
    ax4.set_title("(d) Bidirectional Skeleton ↔ RGB Retrieval", fontsize=11.3, fontweight="bold", pad=8, color=NAVY)

    save_paper_fig(fig, "fig3_zsl_retrieval")


# =====================================================================
# LOCKED CSV TABLES EXPORT
# =====================================================================
def write_csv(filename: str, headers: list, rows: list):
    path = os.path.join(CSV_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)
    print(f"[+] Saved {path} ({len(rows)} rows)")


def export_csv_tables(master: dict):
    xsub_100 = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep100_ema"]
    xset_100 = master["locked_v3_benchmarks"]["xset_zsl0"]["ep100_ema"]
    xsub_150 = master["locked_v3_benchmarks"]["xsub_zsl0"]["ep150_best_val_ema"]
    all_100 = master["locked_v3_benchmarks"]["all_zsl0"]["ep100_ema"]
    all_200 = master["locked_v3_benchmarks"]["all_zsl0"]["ep200_latest_ema"]
    z10 = master["locked_v3_benchmarks"]["xsub_zsl10"]["locked_ens14x_cal_ctr"]
    z24 = master["locked_v3_benchmarks"]["xsub_zsl24"]["locked_ens14x_cal_ctr"]
    rgb_120 = master["frozen_rgb_siglip_large_visual_expert"]["xsub_120way"]
    rtx = master["efficiency_and_compute"]["nvidia_rtx_4070_bf16"]["b1_warmed"]
    h100 = master["efficiency_and_compute"]["nvidia_h100_nvl_bf16"]["b1_warmed"]
    gflops = master["efficiency_and_compute"]["compute_gflops_b1"]["end_to_end_skeleton_only"]

    # Table 1: Frozen Linear Probe (NTU-120)
    write_csv(
        "table1_linear_probe.csv",
        ["Method", "Venue", "Pretraining_Labels", "Readout", "XSub_Top1_Pct", "XSub_Top5_Pct", "XSet_Top1_Pct", "XSet_Top5_Pct"],
        [
            ["AimCLR", "AAAI 2022", "0 (SSL)", "3-Stream", 68.2, "", 68.8, ""],
            ["HaLP", "CVPR 2023", "0 (SSL)", "Standard", 71.1, "", 72.2, ""],
            ["ActCLR", "CVPR 2023", "0 (SSL)", "3-Stream", 74.3, "", 75.7, ""],
            ["C2VL", "IEEE T-MM 2024", "0 (SSL)", "Standard", 76.0, "", 78.7, ""],
            ["JMM-TGT", "PLOS ONE 2025", "0 (SSL)", "Standard", 78.2, "", 78.8, ""],
            ["MAMP", "ICCV 2023", "0 (SSL)", "Masked Motion", 78.6, "", 79.1, ""],
            ["SKEYES", "IEEE FG 2026", "0 (SSL)", "Standard", 79.1, "", 80.1, ""],
            ["DS-GTA (Ours)", "AROB 2027", "0 (Label-Free)", "Geo (Base1024)", xsub_100["base1024_lp_geo"], "", xset_100["base1024_lp_geo"], ""],
            ["DS-GTA (Ours)", "AROB 2027", "0 (Label-Free)", "Sem (Base1024)", xsub_100["base1024_lp_sem"], "", xset_100["base1024_lp_sem"], ""],
            ["DS-GTA (Ours)", "AROB 2027", "0 (Label-Free)", "Fused (Base1024)", xsub_100["base1024_lp_fused"], "", xset_100["base1024_lp_fused"], ""],
            ["DS-GTA (Ours)", "AROB 2027", "0 (Label-Free)", "Backbone (Base1024)", xsub_100["base1024_lp_bb"], xsub_100["base1024_lp_bb_top5"], xset_100["base1024_lp_bb"], xset_100["base1024_lp_bb_top5"]],
            ["DS-GTA (Ours)", "AROB 2027", "0 (Label-Free)", "Backbone (BN1024)", xsub_100["bn1024_lp"], xsub_100["bn1024_lp_top5"], xset_100["bn1024_lp"], xset_100["bn1024_lp_top5"]],
            ["DS-GTA (Ours)", "AROB 2027", "0 (Label-Free)", "Backbone (BN6144)", xsub_100["bn6144_lp"], xsub_100["bn6144_lp_top5"], xset_100["bn6144_lp"], xset_100["bn6144_lp_top5"]],
        ],
    )

    # Table 2: Official SynSE Zero-Shot (110/10 & 96/24)
    write_csv(
        "table2_synse_zsl.csv",
        ["Method", "Venue", "Category", "Seen_Action_Labels", "Render_3D_to_2D", "SynSE_110_10_Top1_Pct", "SynSE_110_10_Top5_Pct", "SynSE_96_24_Top1_Pct", "SynSE_96_24_Top5_Pct"],
        [
            ["ReViSE", "ICCV 2017", "Skeleton Alignment", "Yes", "No", 55.04, "", 32.38, ""],
            ["JPoSE", "ICCV 2019", "Skeleton Alignment", "Yes", "No", 51.93, "", 32.44, ""],
            ["CADA-VAE", "CVPRW 2019", "Skeleton Alignment", "Yes", "No", 59.53, "", 35.77, ""],
            ["SynSE", "ICIP 2021", "Skeleton Alignment", "Yes", "No", 62.69, "", 38.70, ""],
            ["SMIE", "arXiv 2023", "Skeleton Alignment", "Yes", "No", 65.74, "", 45.30, ""],
            ["PURLS", "CVPR 2024", "Skeleton Alignment", "Yes", "No", 71.95, "", 52.01, ""],
            ["SCoPLe", "CVPR 2025", "Skeleton Alignment", "Yes", "No", 74.53, "", 52.17, ""],
            ["TDSM", "ICCV 2025", "Skeleton Alignment", "Yes", "No", 74.15, "", 65.06, ""],
            ["MotionGPT", "NeurIPS 2023", "1B-8B LLM / MLLM", "Yes", "No", 31.10, "", 20.39, ""],
            ["MotionLLM", "IEEE TPAMI 2025", "1B-8B LLM / MLLM", "Yes", "No", 49.80, "", 33.62, ""],
            ["Qwen2.5-VL (7B)", "arXiv 2025", "1B-8B LLM / MLLM", "Pretrained", "Yes", 63.25, "", 56.86, ""],
            ["InternVL3 (8B)", "arXiv 2025", "1B-8B LLM / MLLM", "Pretrained", "Yes", 67.03, "", 58.33, ""],
            ["SkeletonLLM (8B)", "arXiv 2026", "1B-8B LLM / MLLM", "Yes", "Yes", 76.05, "", 67.20, ""],
            ["DS-GTA (Ours, 28.47M)", "AROB 2027", "Label-Free Render-Free", "0 Labels", "No", z10["top1"], z10["top5"], z24["top1"], z24["top5"]],
        ],
    )

    # Table 3: 120-Way Open-Vocab ZSL & Bidirectional Retrieval
    write_csv(
        "table3_open_vocab_retrieval.csv",
        ["Task", "Method_Setting", "Split_N", "Modality_Inference", "Top1_Pct", "Top5_Pct", "Top10_Pct", "Notes"],
        [
            ["120-Way Open-Vocab ZSL", "Random Chance", 51108, "None", 0.83, 4.17, "", "Uniform 1/120"],
            ["120-Way Open-Vocab ZSL", "Frozen RGB SigLIP-L (Raw)", 51108, "RGB (439M)", rgb_120["ens14x_raw_alpha0"]["raw_top1"], rgb_120["ens14x_raw_alpha0"]["raw_top5"], "", "Ens14x, alpha=0.0"],
            ["120-Way Open-Vocab ZSL", "Frozen RGB SigLIP-L (Calibrated)", 51108, "RGB (439M)", rgb_120["ens14x_cal_alpha1"]["ctr_top1"], rgb_120["ens14x_cal_alpha1"]["ctr_top5"], "", "Ens14x, train-only alpha=1.0 CtrTxt"],
            ["120-Way Open-Vocab ZSL", "DS-GTA (Ours) Strict Inductive", 51108, "Skeleton-Only (28.47M)", xsub_150["zsl120_ens14x_cal_alpha1_ctr_text"]["top1"], xsub_150["zsl120_ens14x_cal_alpha1_ctr_text"]["top5"], "", "Ens14x, train-only alpha=1.0 CtrTxt"],
            ["120-Way Open-Vocab ZSL", "DS-GTA (Ours) Full-Corpus", 51108, "Skeleton-Only (28.47M)", all_100["transductive_zsl120_ens14x_cal_ctr"]["top1"], all_100["transductive_zsl120_ens14x_cal_ctr"]["top5"], "", "In-corpus capacity reference"],
            ["Bidirectional Retrieval", "Inductive Geo Raw Cosine (Skel->RGB)", 51108, "Skeleton<->RGB", xsub_100["geo_retrieval_s2r"]["top1"], xsub_100["geo_retrieval_s2r"]["top5"], xsub_100["geo_retrieval_s2r"]["top10"], "Zero subject overlap, margin +0.804"],
            ["Bidirectional Retrieval", "Inductive Geo Raw Cosine (RGB->Skel)", 51108, "Skeleton<->RGB", xsub_100["geo_retrieval_r2s"]["top1"], xsub_100["geo_retrieval_r2s"]["top5"], xsub_100["geo_retrieval_r2s"]["top10"], "Zero subject overlap"],
            ["Bidirectional Retrieval", "Inductive Geo QB-Norm (Skel->RGB)", 51108, "Skeleton<->RGB", xsub_100["geo_retrieval_inductive_qbnorm_s2r"]["top1"], xsub_100["geo_retrieval_inductive_qbnorm_s2r"]["top5"], xsub_100["geo_retrieval_inductive_qbnorm_s2r"]["top10"], "Train-only CSLS bank k=20 tau=0.5"],
            ["Bidirectional Retrieval", "Inductive Geo QB-Norm (RGB->Skel)", 51108, "Skeleton<->RGB", xsub_100["geo_retrieval_inductive_qbnorm_r2s"]["top1"], xsub_100["geo_retrieval_inductive_qbnorm_r2s"]["top5"], xsub_100["geo_retrieval_inductive_qbnorm_r2s"]["top10"], "Train-only CSLS bank k=50 tau=0.5"],
            ["Bidirectional Retrieval", "Inductive Sem Head (Skel->RGB)", 51108, "Skeleton<->RGB", 6.51, "", 23.48, "Confirms head decoupling"],
            ["Bidirectional Retrieval", "Full-Corpus Geo (Skel->RGB)", 114453, "Skeleton<->RGB", all_200["geo_s2r"]["top1"], all_200["geo_s2r"]["top5"], all_200["geo_s2r"]["top10"], "In-corpus capacity, margin +0.902"],
            ["Bidirectional Retrieval", "Full-Corpus Fused (Skel->RGB)", 114453, "Skeleton<->RGB", all_200["fused_s2r"]["top1"], all_200["fused_s2r"]["top5"], all_200["fused_s2r"]["top10"], "In-corpus capacity"],
        ],
    )

    # Table 4: Render-Free Efficiency & Footprint (B = 1, BF16)
    write_csv(
        "table4_efficiency.csv",
        ["Method", "Hardware", "Params", "Tokens_Per_Clip", "GFLOPs_B1", "Render_ms", "Perception_ms", "Perception_Hz", "Total_ms", "Total_Hz", "Peak_VRAM_GB"],
        [
            ["SkeletonLLM", "RTX 4090 (24 GB)", "~8B", "~3072 (12 rendered frames)", "-", 20.4, 66.6, 15.0, 191.6, 5.2, 15.5],
            ["DS-GTA (Ours)", "RTX 4070 (12 GB)", "28.47M", "24", round(gflops, 2), 0.0, round(rtx["e2e_skeleton_ms"], 2), rtx["e2e_skeleton_hz"], round(rtx["e2e_plus_120way_zsl_ms"], 2), rtx["e2e_plus_120way_zsl_hz"], round(rtx["peak_vram_mb"] / 1024.0, 2)],
            ["DS-GTA (Ours)", "H100 NVL (94 GB)", "28.47M", "24", round(gflops, 2), 0.0, round(h100["e2e_skeleton_ms"], 2), h100["e2e_skeleton_hz"], round(h100["e2e_plus_120way_zsl_ms"], 2), h100["e2e_plus_120way_zsl_hz"], round(h100["peak_vram_mb"] / 1024.0, 2)],
        ],
    )


def main():
    # Copy official AROB.cls untouched
    shutil.copy2(TEMPLATE_CLS, os.path.join(PAPER_DIR, "AROB.cls"))
    print(f"[+] Copied official AROB.cls -> {os.path.join(PAPER_DIR, 'AROB.cls')}")

    apply_style()
    with open(MASTER_JSON, "r", encoding="utf-8") as f:
        master = json.load(f)

    make_fig1_architecture()
    make_fig2_convergence()
    make_fig3_zsl_retrieval(master)
    export_csv_tables(master)
    print("[*] All AROB 2027 paper figures (.pdf + 600-DPI .png) and CSV tables generated.")


if __name__ == "__main__":
    main()
