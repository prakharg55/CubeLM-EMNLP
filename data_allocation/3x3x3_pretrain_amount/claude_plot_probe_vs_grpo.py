"""
Cross-pipeline scatter for 3x3x3 leq11: probe accuracy vs GRPO gain.

Mirrors claude_222_fixed_sft/claude_plot_probe_vs_grpo.py but reads from the
3x3x3 leq11 sweep + fixed_sft probe and inference CSVs.

Each point is one trained model:
  - Sweep ("fixed total budget"):  one point per (ratio_k, epoch) = 40 points
  - Fixed-SFT ("fixed SFT budget"): one point per (ratio_k, pt_epoch) = 41 points

Encodes:
  - Color/marker: pipeline (blue circles = sweep, orange triangles = fixed_sft)
  - Y position:   GRPO gain (percentage points)
  - X position:   mean probe accuracy (last 4 layers = h.12..h.15, avg over timesteps)
  - Marker size (BLUE only): SFT accuracy — visualizes how the sweep's noise is
    actually stratification by SFT amount

Output: claude_333_fixed_sft/claude_probe_grpo_scatter.png
"""
import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr

OUT_PATH = "${REPO}/claude_333_fixed_sft/claude_probe_grpo_scatter.png"

# 333 uses 16 layers; "last 4" = layers 12..15
LAST_N = 4
NUM_LAYERS = 16


def load_probe(path, key_cols):
    """Return {key: mean probe acc over last 4 layers (h.12..h.15) and all timesteps}."""
    acc = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) >= NUM_LAYERS - LAST_N:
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
        "${REPO}/claude_333_sweep/claude_probe_sweep_results.csv",
        "${REPO}/claude_333_sweep/claude_inference_results.csv",
        ["ratio_k", "epoch"],
    )
    fixed = build_pipeline(
        "fixed_sft",
        "${REPO}/claude_333_fixed_sft/claude_probe_sweep_results.csv",
        "${REPO}/claude_333_fixed_sft/claude_inference_results.csv",
        ["ratio_k", "pt_epoch"],
    )

    print(f"Sweep (fixed total):    N={len(sweep)}")
    print(f"Fixed SFT (fixed sft):  N={len(fixed)}")

    fig, ax = plt.subplots(figsize=(8.5, 6))

    # ---- sweep ("fixed total budget") — size encodes SFT accuracy ----
    sw_x = np.array([r["probe"] for r in sweep])
    sw_y = np.array([r["gain_pp"] for r in sweep])
    sw_s = np.array([r["sft"] for r in sweep])

    # 333 GRPO gains tend to be smaller than 222 (smaller action-space confound),
    # so cap blue-size mapping at the 95th percentile of observed SFT to retain dynamic range.
    sft_cap = max(0.05, float(np.quantile(sw_s, 0.95))) if len(sw_s) else 0.20

    def blue_size(sft):
        return 25 + np.clip(sft, 0, sft_cap) / sft_cap * 215

    ax.scatter(sw_x, sw_y, s=blue_size(sw_s),
               c="#4C72B0", marker="o", alpha=0.65,
               edgecolor="white", linewidth=0.8,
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
    if mask.sum() >= 2:
        m, b = np.polyfit(fx_x[mask], fx_y[mask], 1)
        x_lo = max(0.0, fx_x.min() - 0.02)
        x_hi = min(1.0, fx_x.max() + 0.02)
        xs = np.linspace(x_lo, x_hi, 50)
        ax.plot(xs, m * xs + b, c="#DD8452", ls="-", lw=2.2, alpha=0.9, zorder=2)
        r_fixed_sft, _ = pearsonr(fx_x[mask], fx_y[mask])
        # Drop the callout near the line, slightly above its midpoint.
        cx = 0.5 * (x_lo + x_hi)
        cy = m * cx + b
        ax.text(cx, max(0.0, cy - 4),
                f"r = {r_fixed_sft:.2f}",
                fontsize=22, color="#DD8452", fontweight="bold",
                ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.35",
                          facecolor="white", alpha=0.9,
                          edgecolor="#DD8452", linewidth=1.5))

    # ---- Capture main legend handles BEFORE creating size proxies ----
    h1, l1 = ax.get_legend_handles_labels()

    # ---- Blue-only size legend (proxy via Line2D) ----
    from matplotlib.lines import Line2D
    size_values = [round(0.25 * sft_cap, 3),
                   round(0.55 * sft_cap, 3),
                   round(1.00 * sft_cap, 3)]
    size_handles = [
        Line2D([0], [0], marker="o", linestyle="",
               markersize=np.sqrt(blue_size(v)),
               markerfacecolor="#4C72B0", markeredgecolor="white",
               markeredgewidth=0.8, alpha=0.65,
               label=f"SFT acc = {v:.2f}")
        for v in size_values
    ]

    # Main legend (top-left), size legend (slightly below it)
    leg1 = ax.legend(h1, l1, loc="upper left", fontsize=10,
                     frameon=True, framealpha=0.92, borderpad=0.6)
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, loc="upper left",
              bbox_to_anchor=(0.0, 0.82), fontsize=9,
              title="blue circle size", title_fontsize=9,
              frameon=True, framealpha=0.92, borderpad=0.4)

    ax.set_xlabel("World-model quality (probe accuracy)", fontsize=12)
    ax.set_ylabel("GRPO gain (percentage points)", fontsize=12)
    ax.set_title("Better world models → bigger GRPO gains  (3x3x3, leq11)",
                 fontsize=14, fontweight="bold", pad=12)
    ax.grid(alpha=0.25)
    ax.axhline(0, c="k", lw=0.5, alpha=0.3)
    # Y-axis range — auto scale, but never below 0 by more than 2pp
    y_max = max(sw_y.max() if len(sw_y) else 0, fx_y.max() if len(fx_y) else 0)
    ax.set_xlim(0.30, 0.90)
    ax.set_ylim(-2, max(10, y_max * 1.1))

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
