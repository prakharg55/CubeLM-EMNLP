"""
Plot probe accuracy results for the 3x3x3 fig4 (workshop Figure 2 analog).

Reads JSON results from:
  ${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_uniform_fig4/

Model names (after push_to_hub):
  sft_seed_{seed}_fig4_d1
  sft_seed_{seed}_fig4_d1d2
  sft_seed_{seed}_pretrain_fig4_d1
  sft_seed_{seed}_pretrain_fig4_d1d2
  joint_seed_{seed}_fig4_d1
  joint_seed_{seed}_fig4_d1d2

Produces (workshop Figure 2 layout):
1. claude_probe_fig4_d1d2.png — 3 panels (Fine-Tune | Pre-Train + Fine-Tune | Joint Train),
   each panel: x=timestep, y=probe accuracy, lines=layer, averaged across 5 seeds.
   Uses d1d2 variants (matches workshop's "trained on full data" setup).
2. claude_probe_fig4_d1.png — same 3-panel layout for d1 variants. These are the
   models GRPO is built on, so the probe values feed into the RQ2 (probe ↔ GRPO gain)
   analysis.
3. claude_probe_fig4_results.csv — flat dump.

Mirrors ${LEGACY_REPO}/final_probes/intermediate_states_plot_final.py with
333 specifics (16 layers, 21 timesteps for uniform 1-20 data, fig4 model naming).
"""
import os
import csv
import glob
import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_uniform_fig4"
OUT_DIR = "${REPO}/claude_333_fig4"

NUM_LAYERS = 16
NUM_TIMESTEPS = 21  # 0..20 (full uniform 1-20 data; can crop to 12 in reporting if desired)

KEY_SEQ_AVG = "% sequence correct on average"


def parse_model_name(fname):
    """Return (strategy, data_split, seed) or None.

    strategy in {"FT", "PT+FT", "Joint"}, data_split in {"d1", "d1d2"}.
    """
    m = re.match(r"^(sft|joint)_seed_(\d+)_(pretrain_)?fig4_(d1d2|d1)\.json$", fname)
    if not m:
        return None
    head, seed, has_pt, data_split = m.groups()
    seed = int(seed)
    if head == "joint":
        strategy = "Joint"
    elif has_pt:
        strategy = "PT+FT"
    else:
        strategy = "FT"
    return strategy, data_split, seed


def load_all():
    """Returns: data[strategy][data_split][seed][timestep][layer] = avg accuracy."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(dict))))

    files_found = 0
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json"))):
        parsed = parse_model_name(os.path.basename(path))
        if not parsed:
            continue
        strategy, data_split, seed = parsed
        with open(path) as f:
            raw = json.load(f)
        for ts_str, layers in raw.items():
            ts = int(ts_str)
            for lyr_str, metrics in layers.items():
                lyr = int(lyr_str)
                data[strategy][data_split][seed][ts][lyr] = metrics[KEY_SEQ_AVG]
        files_found += 1

    print(f"Loaded {files_found} probe result files")
    return data


def plot_workshop_style(data, data_split, out_filename):
    """3-panel Figure 2 layout (FT | PT+FT | Joint), x=timestep, y=acc, lines=layer.

    Averages across all available seeds for each (strategy, layer, timestep) cell.
    """
    plt.rcParams.update({"font.size": 12})
    strategies = ["FT", "PT+FT", "Joint"]
    titles = {"FT": "Fine-Tune",
              "PT+FT": "Pre-Train + Fine-Tune",
              "Joint": "Joint Train"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    cmap = plt.cm.viridis(np.linspace(0, 1, NUM_LAYERS))

    n_seeds_per_strategy = {}
    for i, strat in enumerate(strategies):
        ax = axes[i]
        seeds_dict = data[strat].get(data_split, {})
        n_seeds_per_strategy[strat] = len(seeds_dict)
        if not seeds_dict:
            ax.set_title(f"{titles[strat]} (no data)")
            continue
        for lyr in range(NUM_LAYERS):
            xs, ys = [], []
            for ts in range(NUM_TIMESTEPS):
                vals = []
                for seed, ts_dict in seeds_dict.items():
                    if lyr in ts_dict.get(ts, {}):
                        vals.append(ts_dict[ts][lyr])
                if vals:
                    xs.append(ts)
                    ys.append(np.mean(vals))
            if xs:
                ax.plot(xs, ys, "o-", color=cmap[lyr], label=f"{lyr}",
                        markersize=3.5, lw=1.0)
        ax.set_title(f"{titles[strat]} (N={len(seeds_dict)} seeds)")
        ax.set_xlabel("Timestep")
        ax.set_xticks(range(NUM_TIMESTEPS))
        ax.set_ylim(-0.025, 1.025)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel("Probe accuracy")
            ax.legend(title="Layer", loc="lower left", fontsize=7, ncol=4)

    fig.suptitle(f"3x3x3 Probing (uniform_fig4, data split = {data_split})",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(OUT_DIR, out_filename)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}  (seeds per strategy: {n_seeds_per_strategy})")


def dump_csv(data):
    out = os.path.join(OUT_DIR, "claude_probe_fig4_results.csv")
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "strategy", "data_split", "seed", "timestep", "layer",
            "pct_seq_correct_avg",
        ])
        for strategy in sorted(data.keys()):
            for data_split in sorted(data[strategy].keys()):
                for seed in sorted(data[strategy][data_split].keys()):
                    for ts in sorted(data[strategy][data_split][seed].keys()):
                        for lyr in sorted(data[strategy][data_split][seed][ts].keys()):
                            writer.writerow([
                                strategy, data_split, seed, ts, lyr,
                                data[strategy][data_split][seed][ts][lyr],
                            ])
    print(f"Saved: {out}")


def main():
    data = load_all()
    if not data:
        print(f"No probe results found in {RESULTS_DIR}")
        return
    plot_workshop_style(data, "d1d2", "claude_probe_fig4_d1d2.png")
    plot_workshop_style(data, "d1",   "claude_probe_fig4_d1.png")
    dump_csv(data)


if __name__ == "__main__":
    main()
