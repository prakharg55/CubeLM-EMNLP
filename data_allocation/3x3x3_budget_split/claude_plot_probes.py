"""
Plot probe accuracy results from the 3x3x3 leq11 sweep.

Mirrors claude_222_sweep/claude_plot_probes.py with 333-specific changes:
- 16 layers (h.0..h.15) instead of 8 → "last 4 layers" = h.12..h.15
- Same 12 timesteps (0..11) since data is leq11
- Reads from ${LEGACY_REPO}/final_probes/...

File naming pattern (sft_r{k}of8_epoch{N}.json) matches 222 sweep, so the parsing
regex is identical.

Produces:
1. claude_probe_accuracy_vs_ratio_by_epoch.png (last 4 layers, single panel, curves per epoch)
2. claude_probe_accuracy_vs_ratio_by_layer.png (per-layer mean at final epoch)
3. claude_probe_accuracy_per_layer.png (16-panel grid, one per layer, curves per epoch)
4. claude_probe_accuracy_per_timestep.png (8-panel grid, one per ratio, curves per layer)
5. claude_probe_sweep_results.csv (full per-(ratio, epoch, timestep, layer) dump)
"""
import os
import csv
import glob
import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_leq11_sweep"
OUT_DIR = "${REPO}/claude_333_sweep"

NUM_LAYERS = 16
NUM_TIMESTEPS = 12  # 0..11
NUM_EPOCHS = 5
NUM_RATIOS = 8  # 0/8 .. 7/8

KEY_SEQ_AVG = "% sequence correct on average"
KEY_SEQ_ENTIRE = "% of sequences entirely correct"


def load_all():
    """Returns: data[ratio_k][epoch_N][timestep][layer] = {avg, entire}"""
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
    """Mean accuracy over last-N layers + all timesteps, vs ratio, curves per epoch."""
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
    ax.set_title("Probe Accuracy vs Pretrain Ratio (3x3x3 leq11 SFT sweep)")
    ax.legend()
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(0, 1.025)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_ratio_by_epoch.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_accuracy_vs_ratio_by_layer(data, epoch=NUM_EPOCHS):
    """Per-layer accuracy (averaged over timesteps) vs ratio, at a fixed epoch."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.viridis(np.linspace(0, 1, NUM_LAYERS))

    for lyr in range(NUM_LAYERS):
        xs, ys = [], []
        for k in range(NUM_RATIOS):
            if epoch not in data[k]:
                continue
            accs = [data[k][epoch][ts][lyr]["avg"]
                    for ts in range(NUM_TIMESTEPS) if lyr in data[k][epoch].get(ts, {})]
            if accs:
                xs.append(k / 8.0)
                ys.append(np.mean(accs))
        if xs:
            ax.plot(xs, ys, "o-", color=colors[lyr],
                    label=f"L{lyr}", markersize=4, lw=1.0)

    ax.set_xlabel("Pretrain Ratio (fraction of D1)")
    ax.set_ylabel("Mean probe accuracy (avg over timesteps)")
    ax.set_title(f"Per-Layer Probe Accuracy vs Pretrain Ratio (3x3x3 leq11, epoch {epoch})")
    ax.legend(ncol=4, fontsize=7, loc="lower right")
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(0, 1.025)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_ratio_by_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_per_layer_by_epoch(data):
    """16-panel grid (one per layer), showing probe accuracy vs ratio with curves per epoch."""
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=True, sharey=True)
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
                        label=f"ep {ep}", markersize=3)
        ax.set_title(f"Layer {lyr}", fontsize=10)
        ax.set_xlim(-0.05, 0.95)
        ax.set_ylim(0, 1.025)
        ax.grid(True, alpha=0.3)
        if lyr == 0:
            ax.legend(loc="lower right", fontsize=7)
        if lyr >= 12:
            ax.set_xlabel("Pretrain Ratio")
        if lyr % 4 == 0:
            ax.set_ylabel("Probe accuracy")

    fig.suptitle("Per-Layer Probe Accuracy vs Pretrain Ratio (3x3x3 leq11 SFT sweep)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_per_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_per_timestep(data, epoch=NUM_EPOCHS):
    """8-panel grid (one per ratio), showing accuracy vs timestep with lines per layer."""
    plt.rcParams.update({"font.size": 9})
    cmap = plt.cm.viridis(np.linspace(0, 1, NUM_LAYERS))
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
                ax.plot(xs, ys, "o-", color=cmap[lyr], label=f"L{lyr}",
                        markersize=3, lw=0.9)
        ax.set_title(f"Pretrain {k}/8 : SFT {8 - k}/8")
        ax.set_ylim(-0.025, 1.025)
        ax.set_xticks(range(0, NUM_TIMESTEPS))
        ax.grid(True, alpha=0.3)
        if k == 0:
            ax.legend(title="Layer", loc="lower left", fontsize=6, ncol=4)
        if k >= 4:
            ax.set_xlabel("Timestep")
        if k % 4 == 0:
            ax.set_ylabel("Probe accuracy")

    fig.suptitle(f"Per-Ratio Probe Accuracy by Layer and Timestep (3x3x3 leq11, epoch {epoch})",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_per_timestep.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def dump_csv(data):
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
