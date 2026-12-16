#!/usr/bin/env python3
"""
Clean AROB 2027 Backup Q&A Confusion Matrix Renderer (qa1-qa3)

Loads locked .npy confusion matrices from eval_artifacts/v3_analysis/ and renders:
  1. qa1_synse_110_10_confusion.{png,svg}          (10x10, Ep 100 Calibrated, no outer title, no Axxx IDs)
  2. qa2_synse_110_10_epoch_progression.{png,svg}  (3-panel Ep 10 -> Ep 100 -> Ep 200, no outer title, no Axxx IDs)
  3. qa3_synse_96_24_confusion.{png,svg}           (24x24, Ep 100 Calibrated, no outer title, no Axxx IDs)

Style: 300 DPI PNG + editable SVG, pure white background, tight bbox,
       Deep Slate Teal colormap, clean sans-serif typography.
"""

import os

os.environ.setdefault("MPLCONFIGDIR", "/nashome/nurul/PGMT_Code/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


BASE_DIR = "/nashome/nurul/PGMT_Code"
NPY_DIR = os.path.join(BASE_DIR, "eval_artifacts/v3_analysis")
QA_DIR = os.path.join(BASE_DIR, "AROB27/presentation/assets/backup_qa")
os.makedirs(QA_DIR, exist_ok=True)

NAVY = "#1B365D"
TEXT_DARK = "#0F172A"
TEAL_CMAP = LinearSegmentedColormap.from_list(
    "dsgta_teal", ["#FFFFFF", "#E0F2F1", "#80CBC4", "#0F766E", "#134E4A"]
)

NAMES_10 = [
    "Drop",
    "Wear jacket",
    "Salute",
    "Touch head",
    "Punch/slap",
    "Juggle balls",
    "Put in bag",
    "Cross arms",
    "Butt kicks",
    "Wield knife",
]

NAMES_24 = [
    "Pickup",
    "Clapping",
    "Writing",
    "Take off shoe",
    "Take off glasses",
    "Take off hat",
    "Hand waving",
    "Type keyboard",
    "Shake head",
    "Cross hands",
    "Touch back",
    "Punch/slap",
    "Walk apart",
    "Thumb up",
    "Make OK sign",
    "Fold paper",
    "Cream on face",
    "Take off bag",
    "Throw up hat",
    "Hands up",
    "Blow nose",
    "Carry together",
    "Take photo",
    "Rock-paper-scis.",
]


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "axes.edgecolor": NAVY,
        "axes.linewidth": 1.0,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "text.color": TEXT_DARK,
        "svg.fonttype": "none",
    })


def save_dual(fig, stem: str):
    for ext in ("png", "svg"):
        p = os.path.join(QA_DIR, f"{stem}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)
    print(f"[+] Saved {os.path.join(QA_DIR, stem)}.{{png,svg}}")


def row_norm_pct(cm: np.ndarray) -> np.ndarray:
    return cm.astype(np.float64) / cm.sum(axis=1, keepdims=True).clip(min=1) * 100.0


def diagonal_locked_largest_remainder(cm: np.ndarray, decimals: int = 0) -> np.ndarray:
    """
    Applies per-row Largest-Remainder Rounding to scaled percentages while strictly
    locking every diagonal cell to its exact independently rounded raw recall.
    Guarantees every displayed row sums to exact 100.0% (decimals=1) or 100% (decimals=0).
    """
    raw = row_norm_pct(cm)
    scale = 10 ** decimals
    target = 100 * scale
    n = cm.shape[0]
    disp = np.zeros((n, n), dtype=np.int64)

    for i in range(n):
        # 1. Diagonal Lock Rule: exact independent rounding of raw diagonal recall
        diag_exact = raw[i, i] * scale
        diag_round = int(round(diag_exact))
        disp[i, i] = diag_round

        # 2. Largest-Remainder Rounding strictly on off-diagonal entries
        off_idx = [j for j in range(n) if j != i]
        budget = target - diag_round
        exacts = {j: raw[i, j] * scale for j in off_idx}
        floors = {j: int(np.floor(exacts[j])) for j in off_idx}
        rems = {j: exacts[j] - floors[j] for j in off_idx}

        diff = budget - sum(floors.values())
        if diff > 0:
            # Prefer non-zero raw off-diagonals ranked by (remainder, raw_pct)
            nz = [j for j in off_idx if cm[i, j] > 0]
            nz.sort(key=lambda j: (rems[j], raw[i, j]), reverse=True)
            k_first = min(diff, len(nz))
            for j in nz[:k_first]:
                floors[j] += 1
            rem_diff = diff - k_first
            if rem_diff > 0:
                # Absorb any excess strictly on the largest off-diagonal cell
                top_j = max(nz if nz else off_idx, key=lambda j: raw[i, j])
                floors[top_j] += rem_diff
        elif diff < 0:
            # Absorb negative remainder strictly from largest positive off-diagonal cell(s)
            need = -diff
            cand = sorted([j for j in off_idx if floors[j] > 0], key=lambda j: raw[i, j], reverse=True)
            for j in cand:
                take = min(need, floors[j])
                floors[j] -= take
                need -= take
                if need == 0:
                    break

        for j in off_idx:
            disp[i, j] = floors[j]

        # Programmatic assertions: exact diagonal lock & exact 100% row sum
        assert disp[i, i] == int(round(raw[i, i] * scale)), f"Diagonal lock violated at row {i}"
        assert int(disp[i].sum()) == target, f"Row {i} sum={disp[i].sum()} != {target}"

    return disp


def render_qa1():
    cm = np.load(os.path.join(NPY_DIR, "xsub_zsl10_synse_cm10_ens14x_ep100.npy"))
    acc = 100.0 * np.trace(cm) / cm.sum()
    cm_norm = row_norm_pct(cm)
    disp = diagonal_locked_largest_remainder(cm, decimals=1)
    assert np.all(disp.sum(axis=1) == 1000), "qa1 displayed row sum assertion failed!"
    print(f"[*] qa1 Ep100 Ens14x 10x10 verified Top-1 = {acc:.2f}% (N={cm.sum()}) | ALL 10 rows sum to exact 100.0% (diag locked)")

    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=300)
    im = ax.imshow(cm_norm, cmap=TEAL_CMAP, vmin=0.0, vmax=100.0, aspect="equal")

    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xticklabels(NAMES_10, rotation=38, ha="right", fontsize=11.0, color=NAVY)
    ax.set_yticklabels(NAMES_10, fontsize=11.0, color=NAVY)
    ax.set_xlabel("Predicted Unseen Class", fontsize=13.0, fontweight="bold", color=NAVY, labelpad=8)
    ax.set_ylabel("Ground-Truth Unseen Class", fontsize=13.0, fontweight="bold", color=NAVY, labelpad=8)

    for i in range(10):
        for j in range(10):
            dv = disp[i, j]
            if dv > 0 or i == j:
                txt_col = "#FFFFFF" if cm_norm[i, j] >= 52.0 else TEXT_DARK
                fw = "bold" if i == j else "normal"
                ax.text(j, i, f"{dv / 10.0:.1f}", ha="center", va="center", fontsize=9.2, color=txt_col, fontweight=fw)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row-Normalized Prediction (%)", fontsize=11.5, fontweight="bold", color=NAVY)
    cbar.ax.tick_params(labelsize=10.5)
    plt.tight_layout()
    save_dual(fig, "qa1_synse_110_10_confusion")


def render_qa2():
    cm10 = np.load(os.path.join(NPY_DIR, "xsub_zsl10_synse_cm10_ens14x_ep10.npy"))
    cm100 = np.load(os.path.join(NPY_DIR, "xsub_zsl10_synse_cm10_ens14x_ep100.npy"))
    cm200 = np.load(os.path.join(NPY_DIR, "xsub_zsl10_synse_cm10_ens14x_ep200.npy"))
    accs = [100.0 * np.trace(c) / c.sum() for c in (cm10, cm100, cm200)]

    panels = [
        (f"(a) Epoch 10 ({accs[0]:.2f}%)", cm10),
        (f"(b) Epoch 100 Best ({accs[1]:.2f}%)", cm100),
        (f"(c) Epoch 200 Final ({accs[2]:.2f}%)", cm200),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.8), dpi=300, sharey=True, gridspec_kw={"wspace": 0.10})
    last_im = None
    for idx, (hdr, cm) in enumerate(panels):
        ax = axes[idx]
        norm = row_norm_pct(cm)
        disp = diagonal_locked_largest_remainder(cm, decimals=0)
        assert np.all(disp.sum(axis=1) == 100), f"qa2 panel {idx} row sum assertion failed!"
        last_im = ax.imshow(norm, cmap=TEAL_CMAP, vmin=0.0, vmax=100.0, aspect="equal")
        ax.set_xticks(range(10))
        ax.set_xticklabels(NAMES_10, rotation=40, ha="right", fontsize=9.8, color=NAVY)
        if idx == 0:
            ax.set_yticks(range(10))
            ax.set_yticklabels(NAMES_10, fontsize=10.2, color=NAVY)
            ax.set_ylabel("Ground-Truth Unseen Class", fontsize=12.0, fontweight="bold", color=NAVY, labelpad=8)
        ax.set_xlabel("Predicted Unseen Class", fontsize=11.0, fontweight="bold", color=NAVY, labelpad=6)
        ax.set_title(hdr, fontsize=13.0, fontweight="bold", color=NAVY, pad=10)
        for i in range(10):
            for j in range(10):
                dv = disp[i, j]
                if dv > 0 or i == j:
                    txt_col = "#FFFFFF" if norm[i, j] >= 52.0 else TEXT_DARK
                    fw = "bold" if i == j else "normal"
                    ax.text(j, i, f"{dv:d}", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight=fw)

    print(f"[*] qa2 verified Top-1s: Ep10={accs[0]:.2f}%, Ep100={accs[1]:.2f}%, Ep200={accs[2]:.2f}% | ALL 30 rows sum to exact 100% (diag locked)")
    cbar = fig.colorbar(last_im, ax=axes.ravel().tolist(), fraction=0.017, pad=0.02)
    cbar.set_label("Row-Normalized Prediction (%)", fontsize=11.5, fontweight="bold", color=NAVY)
    cbar.ax.tick_params(labelsize=10.5)
    save_dual(fig, "qa2_synse_110_10_epoch_progression")


def render_qa3():
    cm = np.load(os.path.join(NPY_DIR, "xsub_zsl24_synse_cm24_ens14x_ep100.npy"))
    acc = 100.0 * np.trace(cm) / cm.sum()
    cm_norm = row_norm_pct(cm)
    disp = diagonal_locked_largest_remainder(cm, decimals=0)
    assert np.all(disp.sum(axis=1) == 100), "qa3 displayed row sum assertion failed!"
    print(f"[*] qa3 Ep100 Ens14x 24x24 verified Top-1 = {acc:.2f}% (N={cm.sum()}) | ALL 24 rows sum to exact 100% (diag locked)")

    fig, ax = plt.subplots(figsize=(14.4, 12.4), dpi=300)
    im = ax.imshow(cm_norm, cmap=TEAL_CMAP, vmin=0.0, vmax=100.0, aspect="equal")

    ax.set_xticks(range(24))
    ax.set_yticks(range(24))
    ax.set_xticklabels(NAMES_24, rotation=45, ha="right", fontsize=10.2, color=NAVY)
    ax.set_yticklabels(NAMES_24, fontsize=10.2, color=NAVY)
    ax.set_xlabel("Predicted Unseen Class", fontsize=13.5, fontweight="bold", color=NAVY, labelpad=10)
    ax.set_ylabel("Ground-Truth Unseen Class", fontsize=13.5, fontweight="bold", color=NAVY, labelpad=10)

    for i in range(24):
        for j in range(24):
            dv = disp[i, j]
            if dv > 0 or i == j:
                txt_col = "#FFFFFF" if cm_norm[i, j] >= 52.0 else TEXT_DARK
                fw = "bold" if i == j else "normal"
                ax.text(j, i, f"{dv:d}", ha="center", va="center", fontsize=7.6, color=txt_col, fontweight=fw)

    cbar = fig.colorbar(im, ax=ax, fraction=0.038, pad=0.025)
    cbar.set_label("Row-Normalized Prediction (%)", fontsize=12.0, fontweight="bold", color=NAVY)
    cbar.ax.tick_params(labelsize=11.0)
    plt.tight_layout()
    save_dual(fig, "qa3_synse_96_24_confusion")


def main():
    apply_style()
    render_qa1()
    render_qa2()
    render_qa3()
    print("[*] All 3 clean backup Q&A confusion matrices generated.")


if __name__ == "__main__":
    main()
