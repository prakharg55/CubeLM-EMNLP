"""
Plot probe accuracy results from the 3x3x3 leq11 fixed_sft experiment.

Mirrors claude_222_fixed_sft/claude_plot_probes.py with 333-specific changes:
- 16 layers (h.0..h.15) instead of 8
- Reads from ${LEGACY_REPO}/final_probes/...

Model naming:
  - sft_fxsft_r0of8_epoch3                       (no pretrain, ratio_k=0)
  - sft_fxsft_r{k}of8_pt{N}ep_epoch3 for k=1..8  (ratio_k=k, pt_epoch=N)

Produces:
1. claude_probe_accuracy_vs_pt_fraction_by_ptepoch.png
2. claude_probe_accuracy_vs_pt_fraction_by_layer.png
3. claude_probe_accuracy_per_layer.png  (16-panel grid)
4. claude_probe_accuracy_per_timestep.png  (9-panel grid for k=0..8)
5. claude_probe_sweep_results.csv
"""
import os
import csv
import glob
import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_leq11_fixed_sft"
OUT_DIR = "${REPO}/claude_333_fixed_sft"

NUM_LAYERS = 16
NUM_TIMESTEPS = 12
NUM_PT_EPOCHS = 5
NUM_FRACTIONS = 9  # k = 0..8

KEY_SEQ_AVG = "% sequence correct on average"
KEY_SEQ_ENTIRE = "% of sequences entirely correct"


def load_all():
    """Returns: data[k][pt_ep][timestep][layer] = {avg, entire}.

    Tries the per-config JSONs first; falls back to the aggregated CSV
    (claude_probe_sweep_results.csv) when JSONs aren't available locally.
    """
    pat_np = re.compile(r"^sft_fxsft_r(\d)of8_epoch3\.json$")
    pat_pt = re.compile(r"^sft_fxsft_r(\d)of8_pt(\d)ep_epoch3\.json$")
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    files_found = 0
    json_glob = os.path.join(RESULTS_DIR, "sft_fxsft_*.json")
    for path in sorted(glob.glob(json_glob)):
        fname = os.path.basename(path)
        m_np = pat_np.match(fname)
        m_pt = pat_pt.match(fname)
        if m_np:
            k = int(m_np.group(1)); pt_ep = 0
        elif m_pt:
            k = int(m_pt.group(1)); pt_ep = int(m_pt.group(2))
        else:
            continue
        with open(path) as f:
            raw = json.load(f)
        for ts_str, layers in raw.items():
            ts = int(ts_str)
            for lyr_str, metrics in layers.items():
                lyr = int(lyr_str)
                data[k][pt_ep][ts][lyr] = {
                    "avg": metrics[KEY_SEQ_AVG],
                    "entire": metrics[KEY_SEQ_ENTIRE],
                }
        files_found += 1

    if files_found == 0:
        csv_path = os.path.join(OUT_DIR, "claude_probe_sweep_results.csv")
        if os.path.exists(csv_path):
            with open(csv_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    k = int(row["ratio_k"])
                    pt_ep = int(row["pt_epoch"])
                    ts = int(row["timestep"])
                    lyr = int(row["layer"])
                    data[k][pt_ep][ts][lyr] = {
                        "avg": float(row["pct_seq_correct_avg"]),
                        "entire": float(row["pct_seq_entirely_correct"]),
                    }
            print(f"Loaded probe data from CSV: {csv_path}")
        else:
            print(f"WARNING: no JSONs at {RESULTS_DIR} and no fallback CSV at {csv_path}")
    else:
        print(f"Loaded {files_found} probe result files")
    return data


def _mean_over_layers_timesteps(timesteps_dict, layer_range):
    accs = []
    for ts in range(NUM_TIMESTEPS):
        for lyr in layer_range:
            if lyr in timesteps_dict.get(ts, {}):
                accs.append(timesteps_dict[ts][lyr]["avg"])
    return np.mean(accs) if accs else None


def plot_accuracy_vs_pt_fraction_by_ptepoch(data, last_n_layers=4):
    """Mean accuracy over last-N layers + timesteps, vs PT fraction, curves per PT epoch."""
    # Bigger fonts + flipped color gradient for paper figure (matches Fig 5/7 style).
    with plt.rc_context({"font.size": 14}):
        fig, ax = plt.subplots(figsize=(8, 5))
        # Flipped gradient: higher epoch = darker viridis tone.
        colors = plt.cm.viridis(np.linspace(0.9, 0.2, NUM_PT_EPOCHS))
        layer_range = range(NUM_LAYERS - last_n_layers, NUM_LAYERS)

        if 0 in data and 0 in data[0]:
            y0 = _mean_over_layers_timesteps(data[0][0], layer_range)
            if y0 is not None:
                ax.axhline(y0, color="red", linestyle="--", linewidth=1.5)
                ax.plot(0.0, y0, "s", color="red", markersize=10,
                        markeredgecolor="white", markeredgewidth=1.2)

        for pt_ep in range(1, NUM_PT_EPOCHS + 1):
            xs, ys = [], []
            for k in range(1, NUM_FRACTIONS):
                if pt_ep not in data[k]:
                    continue
                y = _mean_over_layers_timesteps(data[k][pt_ep], layer_range)
                if y is not None:
                    xs.append(k / 8.0)
                    ys.append(y)
            if xs:
                ax.plot(xs, ys, "o-", color=colors[pt_ep - 1],
                        markersize=8, lw=2)

        ax.set_xlabel("Pretrain Fraction (of PT pool)")
        ax.set_ylabel("Probe Accuracy")
        # No legend — 2x2x2 panel's legend serves both.
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0, 1.025)
        ax.grid(True, alpha=0.3)
        fig.suptitle("3$\\times$3$\\times$3", fontsize=22, fontweight="bold")
        fig.tight_layout()
        out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_pt_fraction_by_ptepoch.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"Saved: {out}")


def plot_accuracy_vs_pt_fraction_by_layer(data, pt_epoch=NUM_PT_EPOCHS):
    """Per-layer accuracy vs PT fraction at a fixed PT epoch."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.viridis(np.linspace(0, 1, NUM_LAYERS))

    for lyr in range(NUM_LAYERS):
        xs, ys = [], []
        if 0 in data and 0 in data[0]:
            accs = [data[0][0][ts][lyr]["avg"]
                    for ts in range(NUM_TIMESTEPS) if lyr in data[0][0].get(ts, {})]
            if accs:
                xs.append(0.0)
                ys.append(np.mean(accs))
        for k in range(1, NUM_FRACTIONS):
            if pt_epoch not in data[k]:
                continue
            accs = [data[k][pt_epoch][ts][lyr]["avg"]
                    for ts in range(NUM_TIMESTEPS) if lyr in data[k][pt_epoch].get(ts, {})]
            if accs:
                xs.append(k / 8.0)
                ys.append(np.mean(accs))
        if xs:
            ax.plot(xs, ys, "o-", color=colors[lyr], label=f"L{lyr}",
                    markersize=4, lw=1.0)

    ax.set_xlabel("Pretrain data fraction (of pool)")
    ax.set_ylabel("Mean probe accuracy (avg over timesteps)")
    ax.set_title(f"Per-Layer Probe Accuracy vs Pretrain Fraction (3x3x3 leq11 fixed_sft, PT epoch {pt_epoch})")
    ax.legend(ncol=4, fontsize=7, loc="lower right")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1.025)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_pt_fraction_by_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_per_layer_by_ptepoch(data):
    """16-panel grid (one per layer), accuracy vs PT fraction with curves per PT epoch."""
    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(4, 4, figsize=(16, 12), sharex=True, sharey=True)
    axes = axes.flatten()
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_PT_EPOCHS))

    for lyr in range(NUM_LAYERS):
        ax = axes[lyr]
        if 0 in data and 0 in data[0]:
            accs0 = [data[0][0][ts][lyr]["avg"]
                     for ts in range(NUM_TIMESTEPS) if lyr in data[0][0].get(ts, {})]
            if accs0:
                y0 = float(np.mean(accs0))
                ax.axhline(y0, color="black", linestyle=":", linewidth=1.0,
                           label="No PT")
                ax.plot(0.0, y0, "ks", markersize=4)

        for pt_ep in range(1, NUM_PT_EPOCHS + 1):
            xs, ys = [], []
            for k in range(1, NUM_FRACTIONS):
                if pt_ep not in data[k]:
                    continue
                accs = [data[k][pt_ep][ts][lyr]["avg"]
                        for ts in range(NUM_TIMESTEPS) if lyr in data[k][pt_ep].get(ts, {})]
                if accs:
                    xs.append(k / 8.0)
                    ys.append(np.mean(accs))
            if xs:
                ax.plot(xs, ys, "o-", color=colors[pt_ep - 1],
                        label=f"PT ep {pt_ep}", markersize=3)

        ax.set_title(f"Layer {lyr}", fontsize=10)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0, 1.025)
        ax.grid(True, alpha=0.3)
        if lyr == 0:
            ax.legend(loc="lower right", fontsize=7)
        if lyr >= 12:
            ax.set_xlabel("Pretrain data fraction")
        if lyr % 4 == 0:
            ax.set_ylabel("Probe accuracy")

    fig.suptitle("Per-Layer Probe Accuracy vs Pretrain Fraction (3x3x3 leq11 fixed_sft)",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_per_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_per_timestep(data, pt_epoch=NUM_PT_EPOCHS):
    """9-panel grid (one per fraction k=0..8), accuracy vs timestep with lines per layer."""
    plt.rcParams.update({"font.size": 9})
    cmap = plt.cm.viridis(np.linspace(0, 1, NUM_LAYERS))
    fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    for k in range(NUM_FRACTIONS):
        ax = axes[k]
        sel_pt_ep = 0 if k == 0 else pt_epoch
        if sel_pt_ep not in data[k]:
            ax.set_title(f"k={k}/8 (no data)")
            continue
        block = data[k][sel_pt_ep]
        for lyr in range(NUM_LAYERS):
            xs, ys = [], []
            for ts in range(NUM_TIMESTEPS):
                if lyr in block.get(ts, {}):
                    xs.append(ts)
                    ys.append(block[ts][lyr]["avg"])
            if xs:
                ax.plot(xs, ys, "o-", color=cmap[lyr], label=f"L{lyr}",
                        markersize=3, lw=0.9)
        label = "no PT" if k == 0 else f"PT ep {pt_epoch}"
        ax.set_title(f"k={k}/8 ({label})")
        ax.set_ylim(-0.025, 1.025)
        ax.set_xticks(range(0, NUM_TIMESTEPS))
        ax.grid(True, alpha=0.3)
        if k == 0:
            ax.legend(title="Layer", loc="lower left", fontsize=6, ncol=4)
        if k >= 6:
            ax.set_xlabel("Timestep")
        if k % 3 == 0:
            ax.set_ylabel("Probe accuracy")

    fig.suptitle("Per-Fraction Probe Accuracy by Layer and Timestep (3x3x3 leq11 fixed_sft)",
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
            "ratio_k", "pt_fraction", "pt_epoch", "timestep", "layer",
            "pct_seq_correct_avg", "pct_seq_entirely_correct",
        ])
        for k in sorted(data.keys()):
            for pt_ep in sorted(data[k].keys()):
                for ts in sorted(data[k][pt_ep].keys()):
                    for lyr in sorted(data[k][pt_ep][ts].keys()):
                        row = data[k][pt_ep][ts][lyr]
                        writer.writerow([
                            k, k / 8.0, pt_ep, ts, lyr,
                            row["avg"], row["entire"],
                        ])
    print(f"Saved: {out}")


def main():
    data = load_all()
    if not data:
        print(f"No probe results found in {RESULTS_DIR}")
        return
    plot_accuracy_vs_pt_fraction_by_ptepoch(data)
    plot_accuracy_vs_pt_fraction_by_layer(data)
    plot_per_layer_by_ptepoch(data)
    plot_per_timestep(data)
    dump_csv(data)


if __name__ == "__main__":
    main()
