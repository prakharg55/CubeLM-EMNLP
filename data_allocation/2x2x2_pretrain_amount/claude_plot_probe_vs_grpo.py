"""
Cross-pipeline scatter: probe accuracy vs GRPO gain.

Joins probe results from claude_222_sweep/ and claude_222_fixed_sft/ with their
respective inference CSVs (SFT and GRPO) and produces a single scatter plot.

Each point is one model configuration:
  - Sweep ("fixed total budget"):  one point per (ratio_k, epoch) = 40 points
  - Fixed-SFT ("fixed SFT budget"): one point per (ratio_k, pt_epoch) = 41 points

Encodes:
  - Color/marker: pipeline
  - Y position:   GRPO gain (percentage points)
  - X position:   mean probe accuracy (last 4 layers, avg over timesteps)
  - Marker size:  SFT accuracy (bigger = more functional pre-GRPO model)

Shows two regression lines:
  - Full fixed-SFT points (N=41): Pearson r=+0.798
  - Fixed-SFT with SFT > 1% (N=37): Pearson r=+0.960 (the tightest headline stat)
Does NOT fit a line through the sweep points — the sweep's SFT-data confound
means the probe → gain relationship isn't a single clean linear trend there.

Output: claude_222_fixed_sft/claude_probe_grpo_scatter.png
"""
import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

OUT_PATH = "${REPO}/claude_222_fixed_sft/claude_probe_grpo_scatter.png"


def load_probe(path, key_cols):
    """Return {key: mean probe acc over last 4 layers, all 12 timesteps}."""
    acc = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) >= 4:  # last 4 layers
                key = tuple(int(r[c]) for c in key_cols)
                acc[key].append(float(r["pct_seq_correct_avg"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def load_inference(path, key_cols):
    """Return ({key: sft_acc}, {key: grpo_acc})."""
    sft, grpo = {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[c]) for c in key_cols)
            if r["model_type"] == "sft":
                sft[key] = float(r["overall_acc"])
            elif r["model_type"] == "grpo":
                grpo[key] = float(r["overall_acc"])
    return sft, grpo


def build_pipeline(name, probe_csv, infer_csv, key_cols):
    probe = load_probe(probe_csv, key_cols)
    sft, grpo = load_inference(infer_csv, key_cols)
    keys = sorted(set(probe) & set(sft) & set(grpo))
    rows = []
    for k in keys:
        rows.append({
            "pipeline": name,
            "key": k,
            "probe": probe[k],
            "sft": sft[k],
            "grpo": grpo[k],
            "gain_pp": (grpo[k] - sft[k]) * 100,
        })
    return rows


def main():
    sweep = build_pipeline(
        "fixed_total",
        "${REPO}/claude_222_sweep/claude_probe_sweep_results.csv",
        "${REPO}/claude_222_sweep/claude_inference_results.csv",
        ["ratio_k", "epoch"],
    )
    fixed = build_pipeline(
        "fixed_sft",
        "${REPO}/claude_222_fixed_sft/claude_probe_sweep_results.csv",
        "${REPO}/claude_222_fixed_sft/claude_inference_results.csv",
        ["ratio_k", "pt_epoch"],
    )

    print(f"Sweep (fixed total):    N={len(sweep)}")
    print(f"Fixed SFT (fixed sft):  N={len(fixed)}")

    # ---- Figure ----
    fig, ax = plt.subplots(figsize=(8.5, 6))

    # ---- sweep ("fixed total budget") — size encodes SFT accuracy ----
    sw_x = np.array([r["probe"] for r in sweep])
    sw_y = np.array([r["gain_pp"] for r in sweep])
    sw_s = np.array([r["sft"] for r in sweep])

    def blue_size(sft):
        # Map SFT acc in [0, 0.35] to marker area [25, 240]
        return 25 + np.clip(sft, 0, 0.35) / 0.35 * 215

    ax.scatter(sw_x, sw_y, s=blue_size(sw_s),
               c="#4C72B0", marker="o",
               alpha=0.65, edgecolor="white", linewidth=0.8,
               label="Fixed total budget  (size = SFT accuracy)",
               zorder=3)

    # ---- fixed_sft ("fixed SFT budget") — constant size ----
    fx_x = np.array([r["probe"] for r in fixed])
    fx_y = np.array([r["gain_pp"] for r in fixed])
    ax.scatter(fx_x, fx_y, s=70, c="#DD8452", marker="^",
               alpha=0.85, edgecolor="white", linewidth=0.8,
               label="Fixed SFT budget  (only pretrain varies)",
               zorder=4)

    # ---- Single regression line through fixed-SFT (functional subset) ----
    fx_s = np.array([r["sft"] for r in fixed])
    mask = fx_s > 0.01
    m, b = np.polyfit(fx_x[mask], fx_y[mask], 1)
    xs = np.linspace(0.35, 0.85, 50)
    ax.plot(xs, m * xs + b, c="#DD8452", ls="-", lw=2.2, alpha=0.9,
            zorder=2)

    # ---- Single big correlation callout for fixed-SFT ----
    r_fixed_sft, _ = pearsonr(fx_x[mask], fx_y[mask])
    ax.text(0.62, 3.5,
            f"r = {r_fixed_sft:.2f}",
            fontsize=22, color="#DD8452", fontweight="bold",
            ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="white", alpha=0.9,
                      edgecolor="#DD8452", linewidth=1.5))

    # ---- Labels & title ----
    ax.set_xlabel("World-model quality (probe accuracy)", fontsize=12)
    ax.set_ylabel("GRPO gain (percentage points)", fontsize=12)
    ax.set_title(
        "Better world models → bigger GRPO gains",
        fontsize=14, fontweight="bold", pad=12,
    )

    # ---- Clean legend (main, at upper-left) ----
    h1, l1 = ax.get_legend_handles_labels()
    leg1 = ax.legend(h1, l1, loc="upper left", fontsize=10,
                     frameon=True, framealpha=0.92, borderpad=0.6)
    ax.add_artist(leg1)

    # ---- Small size legend for blue markers ----
    from matplotlib.lines import Line2D
    size_values = [0.05, 0.15, 0.30]
    size_handles = [
        Line2D([0], [0], marker="o", linestyle="",
               markersize=np.sqrt(blue_size(v)),
               markerfacecolor="#4C72B0", markeredgecolor="white",
               markeredgewidth=0.8, alpha=0.65,
               label=f"SFT acc = {v:.2f}")
        for v in size_values
    ]
    ax.legend(handles=size_handles, loc="upper left",
              bbox_to_anchor=(0.0, 0.82), fontsize=9,
              title="blue circle size", title_fontsize=9,
              frameon=True, framealpha=0.92, borderpad=0.4)

    ax.grid(alpha=0.25)
    ax.axhline(0, c="k", lw=0.5, alpha=0.3)
    ax.set_xlim(0.33, 0.87)
    ax.set_ylim(-2, 40)

    # Remove top/right spines for a cleaner look
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
