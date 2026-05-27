"""
Paper-figure version: 2x2x2 + 3x3x3 probing in a single 6-panel figure.

Layout: 2 rows x 3 columns.
  Top row (2x2x2): Fine-Tune | Pre-Train + Fine-Tune | Joint Train (8 layers)
  Bottom row (3x3x3): same three strategies (16 layers, d1d2 split)

Style follows the original 2x2x2 figure (intermediate_states_plot.py):
plot() + scatter() per layer, no grid, ylim=(-0.025, 1.025). Both rows use
viridis (continuous gradient), sampled at 8 points for the 2x2x2 row (8 layers)
and 16 points for the 3x3x3 row (16 layers), so layer depth reads naturally
from color and the two rows are visually consistent.

Source data:
  2x2x2: ${LEGACY_REPO}/final_probes/intermediate_states_results/  (15 JSONs: 5 seeds x 3 strategies,
         matches the workshop paper's Figure 1 top row)
  3x3x3: ${REPO}/claude_333_fig4/claude_probe_fig4_results.csv (d1d2 rows)

Output: ${REPO}/emnlp_paper/figures/probe_panel.png
"""
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

ROOT = "${REPO}"
DATA_222_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results"
DATA_333_CSV = f"{ROOT}/claude_333_fig4/claude_probe_fig4_results.csv"
OUT_PATH = f"{ROOT}/cubelm_emnlp_new/figures/probes_333/probe_panel.png"

KEY_SEQ_AVG = "% sequence correct on average"
NUM_LAYERS_222 = 8
NUM_TIMESTEPS_222 = 12
NUM_LAYERS_333 = 16
NUM_TIMESTEPS_333 = 21


def load_222():
    """Average over seeds; return data[strategy][(ts, lyr)] = mean acc."""
    groups = defaultdict(list)  # base_model -> list of raw json dicts
    for path in glob.glob(os.path.join(DATA_222_DIR, "*.json")):
        fname = os.path.basename(path)[:-5]
        if "grpo" in fname:
            continue
        # Strip seed: "sft_seed_100_512d_8L_8H_datatype_full" -> "sft_512d_8L_8H_datatype_full"
        head, tail = fname.split("_seed_", 1)
        if "_" in tail:
            _, rest = tail.split("_", 1)
            base = f"{head}_{rest}"
        else:
            base = head
        with open(path) as f:
            groups[base].append(json.load(f))

    out = {}
    for base, jsons in groups.items():
        if "joint" in base:
            strat = "Joint"
        elif "pretrain" in base:
            strat = "PT+FT"
        else:
            strat = "FT"
        per = defaultdict(list)
        for j in jsons:
            for ts_str, layers in j.items():
                for lyr_str, metrics in layers.items():
                    per[(int(ts_str), int(lyr_str))].append(metrics[KEY_SEQ_AVG])
        out[strat] = {k: float(np.mean(v)) for k, v in per.items()}
    return out


def load_333():
    """Average over seeds (d1d2 split only); return data[strategy][(ts, lyr)] = mean."""
    per = defaultdict(list)
    with open(DATA_333_CSV) as f:
        for r in csv.DictReader(f):
            if r["data_split"] != "d1d2":
                continue
            key = (r["strategy"], int(r["timestep"]), int(r["layer"]))
            per[key].append(float(r["pct_seq_correct_avg"]))
    out = defaultdict(dict)
    for (strat, ts, lyr), vals in per.items():
        out[strat][(ts, lyr)] = float(np.mean(vals))
    return out


def plot_row(ax_row, data, strategies, num_layers, num_timesteps, colors,
             titles=None, show_xlabel=False, marker_size=None):
    """Plot one row of 3 panels for a given cube size. No legends here;
    legends are added once per row, outside the rightmost panel."""
    titles_map = {"FT": "Fine-Tune",
                  "PT+FT": "Pre-Train + Fine-Tune",
                  "Joint": "Joint Train"}
    for col, strat in enumerate(strategies):
        ax = ax_row[col]
        strat_data = data.get(strat, {})
        for lyr in range(num_layers):
            ts_list, accs = [], []
            for ts in range(num_timesteps):
                if (ts, lyr) in strat_data:
                    ts_list.append(ts)
                    accs.append(strat_data[(ts, lyr)])
            if ts_list:
                ax.plot(ts_list, accs, label=str(lyr), color=colors(lyr))
                kw = {} if marker_size is None else {"s": marker_size}
                ax.scatter(ts_list, accs, color=colors(lyr), **kw)
        if titles:
            ax.set_title(titles_map[strat])
        ax.set_ylim(-0.025, 1.025)
        if num_timesteps <= 12:
            ax.set_xticks(range(0, num_timesteps))
        else:
            ax.set_xticks(range(0, num_timesteps, 2))
        if show_xlabel:
            ax.set_xlabel("Timestep")
        if col == 0:
            ax.set_ylabel("Accuracy")


def main():
    data_222 = load_222()
    data_333 = load_333()

    plt.rcParams.update({"font.size": 16})
    strategies = ["FT", "PT+FT", "Joint"]

    # Wider, shorter figure. Each panel is ~5.7 x 2.5 inches.
    fig, axes = plt.subplots(2, 3, figsize=(18, 6))

    # Flipped viridis (layer 0 = light, last layer = dark), clipped to [0.1, 0.9] so the
    # gradient does not hit pure yellow / near-black endpoints, which made the prior version
    # feel oversharp.
    _v222 = plt.cm.viridis(np.linspace(0.9, 0.1, NUM_LAYERS_222))
    _v333 = plt.cm.viridis(np.linspace(0.9, 0.1, NUM_LAYERS_333))
    colors_222 = lambda i: _v222[i]
    colors_333 = lambda i: _v333[i]

    # Top row: 2x2x2 (titles, no x-label)
    plot_row(axes[0], data_222, strategies, NUM_LAYERS_222, NUM_TIMESTEPS_222,
             colors_222, titles=True, show_xlabel=False, marker_size=18)
    # Bottom row: 3x3x3 (no titles, x-label, smaller marker for 16-layer density)
    plot_row(axes[1], data_333, strategies, NUM_LAYERS_333, NUM_TIMESTEPS_333,
             colors_333, titles=False, show_xlabel=True, marker_size=14)

    # One legend per row, placed outside the rightmost panel.
    h222, l222 = axes[0, 2].get_legend_handles_labels()
    axes[0, 2].legend(h222, l222, title="Layer",
                       loc="center left", bbox_to_anchor=(1.02, 0.5),
                       fontsize=12, title_fontsize=13, frameon=True,
                       borderaxespad=0.0)
    h333, l333 = axes[1, 2].get_legend_handles_labels()
    axes[1, 2].legend(h333, l333, title="Layer",
                       loc="center left", bbox_to_anchor=(1.02, 0.5),
                       fontsize=10, title_fontsize=12, ncol=2,
                       columnspacing=0.8, handlelength=1.4,
                       frameon=True, borderaxespad=0.0)

    # Row labels on the left — heavier weight + larger size so they read clearly
    # as bold even when font fallback drops "bold" back to normal.
    fig.text(0.005, 0.74, r"$\mathbf{2{\times}2{\times}2}$", rotation=90,
             fontsize=26, va="center", weight="black")
    fig.text(0.005, 0.27, r"$\mathbf{3{\times}3{\times}3}$", rotation=90,
             fontsize=26, va="center", weight="black")

    # Leave room on the left for row labels and on the right for the legends.
    plt.tight_layout(rect=[0.025, 0, 0.92, 1])
    plt.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
