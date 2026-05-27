"""
Fixed_sft-only 2x2x2 probe-vs-GRPO-gain analysis.

The 2x2x2 companion to claude_333_fixed_sft/claude_plot_probe_vs_grpo_fixedsft.py
— same design, so the two figures can sit side by side in the paper.

Shows only the fixed_sft pipeline (sweep models dropped — data-allocation
confound). Produces two figures:

1. claude_probe_grpo_scatter_fixedsft.png
     Raw scatter: 41 models, probe accuracy (world-model quality) vs GRPO gain,
     with a linear fit.

2. claude_probe_grpo_scatter_fixedsft_binned.png
     The same 41 models sorted by probe accuracy and split into 6 equal-count
     bins (~7 models each); each bin shows mean GRPO gain +/- SEM. Averaging
     the per-run noise reveals the underlying shape.

Only difference from the 3x3x3 script: 2x2x2 GPT-2 models have 8 layers, so
"last 4" = h.4..h.7 (NUM_LAYERS=8); paths point at claude_222_fixed_sft/.

The original two-pipeline figure (claude_probe_grpo_scatter.png) is left
untouched as a reference.
"""
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

OUT_RAW = "${REPO}/claude_222_fixed_sft/claude_probe_grpo_scatter_fixedsft.png"
OUT_BINNED = "${REPO}/claude_222_fixed_sft/claude_probe_grpo_scatter_fixedsft_binned.png"
PROBE_CSV = "${REPO}/claude_222_fixed_sft/claude_probe_sweep_results.csv"
INFER_CSV = "${REPO}/claude_222_fixed_sft/claude_inference_results.csv"

# 2x2x2 uses 8 layers; "last 4" = layers 4..7
LAST_N = 4
NUM_LAYERS = 8
KEY_COLS = ["ratio_k", "pt_epoch"]
N_BINS = 6


def load_probe(path):
    """Return {key: mean probe acc over last 4 layers (h.4..h.7) and all timesteps}."""
    acc = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) >= NUM_LAYERS - LAST_N:
                key = tuple(int(r[c]) for c in KEY_COLS)
                acc[key].append(float(r["pct_seq_correct_avg"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def load_inference(path):
    """Return ({key: sft_acc}, {key: grpo_acc})."""
    sft, grpo = {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[c]) for c in KEY_COLS)
            if r["model_type"] == "sft":
                sft[key] = float(r["overall_acc"])
            elif r["model_type"] == "grpo":
                grpo[key] = float(r["overall_acc"])
    return sft, grpo


def load_points():
    """Return (x = probe accuracy, y = GRPO gain pp) arrays over the 41 models."""
    probe = load_probe(PROBE_CSV)
    sft, grpo = load_inference(INFER_CSV)
    keys = sorted(set(probe) & set(sft) & set(grpo))
    x = np.array([probe[k] for k in keys])
    y = np.array([(grpo[k] - sft[k]) * 100 for k in keys])
    return x, y


def plot_raw(x, y):
    """Raw scatter of all 41 fixed_sft models with a linear fit."""
    fig, ax = plt.subplots(figsize=(7.5, 6))

    ax.scatter(x, y, s=70, c="#DD8452", marker="^",
               alpha=0.85, edgecolor="white", linewidth=0.8,
               label="Fixed SFT budget  (only pretrain varies)",
               zorder=4)

    m, b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min() - 0.02, x.max() + 0.02, 50)
    ax.plot(xs, m * xs + b, c="#DD8452", ls="-", lw=2.2, alpha=0.9, zorder=2)

    r_p, _ = pearsonr(x, y)
    ax.text(0.97, 0.06, f"r = {r_p:.2f}",
            transform=ax.transAxes,
            fontsize=19, color="#DD8452", fontweight="bold",
            ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="white", alpha=0.9,
                      edgecolor="#DD8452", linewidth=1.5))

    ax.set_xlabel("World-model quality (probe accuracy)", fontsize=12)
    ax.set_ylabel("GRPO gain (percentage points)", fontsize=12)
    ax.set_title("Better world models → bigger GRPO gains  (2x2x2)",
                 fontsize=14, fontweight="bold", pad=12)
    ax.grid(alpha=0.25)
    ax.axhline(0, c="k", lw=0.5, alpha=0.3)
    ax.legend(loc="upper left", fontsize=10, frameon=True, framealpha=0.92)
    ax.set_xlim(x.min() - 0.03, x.max() + 0.03)
    ax.set_ylim(min(-1.0, y.min() - 1.0), y.max() + 2.0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_RAW, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_RAW}")


def plot_binned(x, y, n_bins=N_BINS):
    """Bin the 41 models into n_bins equal-count groups by probe accuracy;
    plot per-bin mean GRPO gain +/- SEM over the faint raw points."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    groups = np.array_split(np.arange(len(xs)), n_bins)

    bx, by, berr = [], [], []
    for ix in groups:
        bx.append(float(xs[ix].mean()))
        by.append(float(ys[ix].mean()))
        berr.append(float(ys[ix].std(ddof=1) / np.sqrt(len(ix))))
    bx, by, berr = np.array(bx), np.array(by), np.array(berr)

    fig, ax = plt.subplots(figsize=(8, 6))

    # faint raw points for context
    ax.scatter(x, y, s=40, c="#DD8452", marker="^", alpha=0.22,
               edgecolor="none", zorder=2,
               label=f"individual models (N={len(x)})")

    # faint overall linear fit, for contrast with the binned shape
    m, b = np.polyfit(x, y, 1)
    r_p, _ = pearsonr(x, y)
    xs_fit = np.linspace(x.min() - 0.02, x.max() + 0.02, 50)
    ax.plot(xs_fit, m * xs_fit + b, c="grey", ls="--", lw=1.5, alpha=0.7,
            zorder=3, label=f"linear fit (r = {r_p:.2f})")

    # binned means +/- SEM
    ax.errorbar(bx, by, yerr=berr, fmt="o-", color="#C44E1B",
                lw=2.6, markersize=9, capsize=4, elinewidth=1.7,
                markeredgecolor="white", markeredgewidth=1.0, zorder=6,
                label=f"binned mean ± SEM ({n_bins} equal-count bins)")

    ax.set_xlabel("World-model quality (probe accuracy)", fontsize=12)
    ax.set_ylabel("GRPO gain (percentage points)", fontsize=12)
    ax.set_title("GRPO gain vs world-model quality — fixed_sft, binned  (2x2x2)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9, frameon=True, framealpha=0.92)
    ax.set_xlim(x.min() - 0.03, x.max() + 0.03)
    ax.set_ylim(y.min() - 1.5, y.max() + 1.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_BINNED, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_BINNED}")


def main():
    x, y = load_points()
    print(f"Fixed SFT (2x2x2): N={len(x)}")
    r_p, _ = pearsonr(x, y)
    r_s, _ = spearmanr(x, y)
    print(f"  all {len(x)}:  probe vs GRPO gain  Pearson={r_p:.3f}  Spearman={r_s:.3f}")

    # Trend with the low-accuracy floor regime (lowest bin) excluded.
    cut = np.sort(x)[len(x) // N_BINS]
    mask = x >= cut
    rp2, _ = pearsonr(x[mask], y[mask])
    rs2, _ = spearmanr(x[mask], y[mask])
    print(f"  probe>={cut:.3f} (floor bin dropped, N={mask.sum()}):  "
          f"Pearson={rp2:.3f}  Spearman={rs2:.3f}")

    plot_raw(x, y)
    plot_binned(x, y)


if __name__ == "__main__":
    main()
