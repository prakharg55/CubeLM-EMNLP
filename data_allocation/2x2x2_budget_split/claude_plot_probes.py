"""
Plot probe accuracy results from the 2x2x2 sweep.

Reads JSON results from:
  ${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_222_bell2/

Each JSON has the shape:
  { timestep: { layer: { "% sequence correct on average": float,
                         "% of sequences entirely correct": float } } }

Files are named `sft_r{k}of8_epoch{N}.json` for k in 0..7 and N in 1..5.

Produces:
1. claude_probe_accuracy_vs_ratio_by_epoch.png
   - Mean probe accuracy (averaged across timesteps 0-11) for the last 4 layers (h.4-h.7),
     plotted against pretrain ratio, with one curve per epoch. Mirrors the style of
     claude_accuracy_vs_ratio_by_epoch.png (task accuracy plot).

2. claude_probe_accuracy_vs_ratio_by_layer.png
   - Final-epoch (epoch 5) probe accuracy for each layer (h.0-h.7), plotted
     against pretrain ratio. Shows which layers gain/lose world-model quality
     as pretrain fraction increases.

3. claude_probe_accuracy_per_timestep.png
   - 8-panel grid (one per ratio 0/8-7/8), each panel showing final-epoch
     probe accuracy vs timestep with lines per layer. Directly mirrors the
     workshop paper Figure 2 style, but one panel per ratio instead of per
     training strategy.

4. claude_probe_sweep_results.csv
   - Flat CSV: ratio, epoch, layer, timestep, %_seq_correct_avg, %_seq_entirely_correct
"""
import os
import csv
import glob
import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_222_bell2"
OUT_DIR = "${REPO}/claude_222_sweep"

NUM_LAYERS = 8
NUM_TIMESTEPS = 12  # 0..11 for 2x2x2
NUM_EPOCHS = 5
NUM_RATIOS = 8  # 0/8 .. 7/8 (no 8/8 since that's pretrain-only, no SFT)

KEY_SEQ_AVG = "% sequence correct on average"
KEY_SEQ_ENTIRE = "% of sequences entirely correct"


def load_all():
    """
    Returns: data[ratio_k][epoch_N][timestep][layer] = {avg, entire}
    """
    pattern = re.compile(r"^sft_r(\d)of8_epoch(\d)\.json$")
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    files_found = 0
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "sft_r*of8_epoch*.json"))):
        m = pattern.match(os.path.basename(path))
        if not m:
            continue
        k = int(m.group(1))
        N = int(m.group(2))
        with open(path) as f:
            raw = json.load(f)
        for ts_str, layers in raw.items():
            ts = int(ts_str)
            for lyr_str, metrics in layers.items():
                lyr = int(lyr_str)
                data[k][N][ts][lyr] = {
                    "avg": metrics[KEY_SEQ_AVG],
                    "entire": metrics[KEY_SEQ_ENTIRE],
                }
        files_found += 1

    print(f"Loaded {files_found} probe result files")
    return data


def plot_accuracy_vs_ratio_by_epoch(data, last_n_layers=4):
    """Mean accuracy over last-N layers + all timesteps, vs ratio, curves per epoch.

    Metrics for first-N layers are still computed and available in the CSV dump,
    we just keep the aggregated plot focused on the deeper layers.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_EPOCHS))

    layer_range = range(NUM_LAYERS - last_n_layers, NUM_LAYERS)

    for ep in range(1, NUM_EPOCHS + 1):
        xs, ys = [], []
        for k in range(NUM_RATIOS):
            if ep not in data[k]:
                continue
            accs = []
            for ts in range(NUM_TIMESTEPS):
                for lyr in layer_range:
                    if lyr in data[k][ep].get(ts, {}):
                        accs.append(data[k][ep][ts][lyr]["avg"])
            if accs:
                xs.append(k / 8.0)
                ys.append(np.mean(accs))
        if xs:
            ax.plot(xs, ys, "o-", color=colors[ep - 1],
                    label=f"Epoch {ep}", markersize=6)

    ax.set_xlabel("Pretrain Ratio (fraction of D1)")
    ax.set_ylabel(f"Mean probe accuracy (last {last_n_layers} layers, avg over timesteps)")
    ax.set_title("Probe Accuracy vs Pretrain Ratio (2x2x2 SFT sweep)")
    ax.legend()
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(0, 1.025)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_ratio_by_epoch.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_per_layer_by_epoch(data):
    """8-panel grid (one per layer), each showing probe accuracy vs ratio with curves per epoch.

    Shows every layer separately without averaging, so per-layer dynamics across
    ratios and epochs are visible.
    """
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_EPOCHS))

    for lyr in range(NUM_LAYERS):
        ax = axes[lyr]
        for ep in range(1, NUM_EPOCHS + 1):
            xs, ys = [], []
            for k in range(NUM_RATIOS):
                if ep not in data[k]:
                    continue
                accs = [data[k][ep][ts][lyr]["avg"]
                        for ts in range(NUM_TIMESTEPS) if lyr in data[k][ep].get(ts, {})]
                if accs:
                    xs.append(k / 8.0)
                    ys.append(np.mean(accs))
            if xs:
                ax.plot(xs, ys, "o-", color=colors[ep - 1],
                        label=f"ep {ep}", markersize=4)
        ax.set_title(f"Layer {lyr}")
        ax.set_xlim(-0.05, 0.95)
        ax.set_ylim(0, 1.025)
        ax.grid(True, alpha=0.3)
        if lyr == 0:
            ax.legend(loc="lower right", fontsize=8)
        if lyr >= 4:
            ax.set_xlabel("Pretrain Ratio (fraction of D1)")
        if lyr % 4 == 0:
            ax.set_ylabel("Probe accuracy (avg over timesteps)")

    fig.suptitle("Per-Layer Probe Accuracy vs Pretrain Ratio (2x2x2 SFT sweep)",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_per_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_accuracy_vs_ratio_by_layer(data, epoch=NUM_EPOCHS):
    """Per-layer accuracy (averaged over timesteps) vs ratio, at a fixed epoch."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_LAYERS))

    for lyr in range(NUM_LAYERS):
        xs, ys = [], []
        for k in range(NUM_RATIOS):
            if epoch not in data[k]:
                continue
            accs = []
            for ts in range(NUM_TIMESTEPS):
                if lyr in data[k][epoch].get(ts, {}):
                    accs.append(data[k][epoch][ts][lyr]["avg"])
            if accs:
                xs.append(k / 8.0)
                ys.append(np.mean(accs))
        if xs:
            ax.plot(xs, ys, "o-", color=colors[lyr],
                    label=f"Layer {lyr}", markersize=5)

    ax.set_xlabel("Pretrain Ratio (fraction of D1)")
    ax.set_ylabel("Mean probe accuracy (avg over timesteps)")
    ax.set_title(f"Per-Layer Probe Accuracy vs Pretrain Ratio (2x2x2, epoch {epoch})")
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(0, 1.025)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_ratio_by_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_per_timestep(data, epoch=NUM_EPOCHS):
    """8-panel grid (one per ratio), each showing accuracy vs timestep with lines per layer.

    Directly mirrors workshop paper Figure 2 style.
    """
    plt.rcParams.update({"font.size": 10})
    cmap = plt.cm.get_cmap("tab10", NUM_LAYERS)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    axes = axes.flatten()

    for k in range(NUM_RATIOS):
        ax = axes[k]
        if epoch not in data[k]:
            ax.set_title(f"Ratio {k}/8 (no data)")
            continue
        for lyr in range(NUM_LAYERS):
            xs, ys = [], []
            for ts in range(NUM_TIMESTEPS):
                if lyr in data[k][epoch].get(ts, {}):
                    xs.append(ts)
                    ys.append(data[k][epoch][ts][lyr]["avg"])
            if xs:
                ax.plot(xs, ys, "o-", color=cmap(lyr), label=f"{lyr}", markersize=4)
        ax.set_title(f"Pretrain {k}/8 : SFT {8 - k}/8")
        ax.set_ylim(-0.025, 1.025)
        ax.set_xticks(range(0, NUM_TIMESTEPS))
        ax.grid(True, alpha=0.3)
        if k == 0:
            ax.legend(title="Layer", loc="lower left", fontsize=7, ncol=2)
        if k >= 4:
            ax.set_xlabel("Timestep")
        if k % 4 == 0:
            ax.set_ylabel("Probe accuracy")

    fig.suptitle(f"Per-Ratio Probe Accuracy by Layer and Timestep (2x2x2, epoch {epoch})",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_per_timestep.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def dump_csv(data):
    """Flat CSV of every (ratio, epoch, timestep, layer) tuple."""
    out = os.path.join(OUT_DIR, "claude_probe_sweep_results.csv")
    with open(out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "ratio_k", "ratio_label", "ratio_value",
            "epoch", "timestep", "layer",
            "pct_seq_correct_avg", "pct_seq_entirely_correct",
        ])
        for k in sorted(data.keys()):
            for ep in sorted(data[k].keys()):
                for ts in sorted(data[k][ep].keys()):
                    for lyr in sorted(data[k][ep][ts].keys()):
                        row = data[k][ep][ts][lyr]
                        writer.writerow([
                            k, f"{k}/8", k / 8.0,
                            ep, ts, lyr,
                            row["avg"], row["entire"],
                        ])
    print(f"Saved: {out}")


def main():
    data = load_all()
    if not data:
        print(f"No probe results found in {RESULTS_DIR}")
        return
    plot_accuracy_vs_ratio_by_epoch(data)
    plot_accuracy_vs_ratio_by_layer(data)
    plot_per_layer_by_epoch(data)
    plot_per_timestep(data)
    dump_csv(data)


if __name__ == "__main__":
    main()
