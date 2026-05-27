"""
Plot probe accuracy results from the 2x2x2 fixed_sft experiment.

Reads JSON results from:
  ${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_222_fixed_sft/

Model naming:
  - sft_fxsft_r0of8_epoch3                       (no pretrain, ratio_k=0)
  - sft_fxsft_r{k}of8_pt{N}ep_epoch3 for k=1..8  (ratio_k=k, pt_epoch=N)

Axes for fixed_sft:
  - X: pretrain data fraction (k/8)
  - Lines: PT epochs (1-5)
  - Special: r0of8_epoch3 → fraction 0, no PT epoch

Produces:
1. claude_probe_accuracy_vs_pt_fraction_by_ptepoch.png
   - 2-panel plot (first 4 layers vs last 4 layers, side by side).
   - Mean probe accuracy over layers+timesteps, vs PT fraction, curves per PT epoch.
2. claude_probe_accuracy_vs_pt_fraction_by_layer.png
   - Per-layer accuracy vs PT fraction at a fixed PT epoch (5 by default).
3. claude_probe_accuracy_per_timestep.png
   - Grid of panels (one per PT fraction × PT epoch), each showing accuracy vs timestep
     with lines per layer. Uses PT epoch 5 by default.
4. claude_probe_sweep_results.csv
"""
import os
import csv
import glob
import json
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_222_fixed_sft"
OUT_DIR = "${REPO}/claude_222_fixed_sft"

NUM_LAYERS = 8
NUM_TIMESTEPS = 12
NUM_PT_EPOCHS = 5  # PT epochs (1..5) for k>=1
NUM_FRACTIONS = 9  # k = 0..8

KEY_SEQ_AVG = "% sequence correct on average"
KEY_SEQ_ENTIRE = "% of sequences entirely correct"


def load_all():
    """
    Returns: data[k][pt_ep][timestep][layer] = {avg, entire}
        where pt_ep is 0 for the k=0 no-pretrain baseline, else 1..5.
    """
    pat_np = re.compile(r"^sft_fxsft_r(\d)of8_epoch3\.json$")        # no pretrain (k=0)
    pat_pt = re.compile(r"^sft_fxsft_r(\d)of8_pt(\d)ep_epoch3\.json$")  # with pretrain

    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))

    files_found = 0
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, "sft_fxsft_*.json"))):
        fname = os.path.basename(path)
        m_np = pat_np.match(fname)
        m_pt = pat_pt.match(fname)
        if m_np:
            k = int(m_np.group(1))
            pt_ep = 0
        elif m_pt:
            k = int(m_pt.group(1))
            pt_ep = int(m_pt.group(2))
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
    """Mean accuracy over last-N layers + timesteps, vs PT fraction, curves per PT epoch.

    Metrics for first-N layers are still written to the CSV dump.
    """
    # Bigger fonts + flipped color gradient for paper figure (matches Fig 5/7 style).
    with plt.rc_context({"font.size": 14}):
        fig, ax = plt.subplots(figsize=(8, 5))
        # Flipped gradient: higher epoch = darker viridis tone.
        colors = plt.cm.viridis(np.linspace(0.9, 0.2, NUM_PT_EPOCHS))
        layer_range = range(NUM_LAYERS - last_n_layers, NUM_LAYERS)

        # No-pretrain baseline (k=0, pt_ep=0)
        if 0 in data and 0 in data[0]:
            y0 = _mean_over_layers_timesteps(data[0][0], layer_range)
            if y0 is not None:
                ax.axhline(y0, color="red", linestyle="--", linewidth=1.5,
                           label="no pretrain (0/8)")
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
                label = f"{pt_ep} PT epoch" if pt_ep == 1 else f"{pt_ep} PT epochs"
                ax.plot(xs, ys, "o-", color=colors[pt_ep - 1],
                        label=label, markersize=8, lw=2)

        ax.set_xlabel("Pretrain Fraction (of PT pool)")
        ax.set_ylabel("Probe Accuracy")
        ax.legend(fontsize=11, ncol=2, loc="lower center")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0, 1.025)
        ax.grid(True, alpha=0.3)
        fig.suptitle("2$\\times$2$\\times$2", fontsize=22, fontweight="bold")
        fig.tight_layout()
        out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_pt_fraction_by_ptepoch.png")
        fig.savefig(out, dpi=200)
        plt.close(fig)
        print(f"Saved: {out}")


def plot_per_layer_by_ptepoch(data):
    """8-panel grid (one per layer), each showing probe accuracy vs PT fraction
    with curves per PT epoch. The k=0 no-pretrain baseline is shown as a dotted
    horizontal line in every panel.
    """
    plt.rcParams.update({"font.size": 10})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True, sharey=True)
    axes = axes.flatten()
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_PT_EPOCHS))

    for lyr in range(NUM_LAYERS):
        ax = axes[lyr]
        # No-pretrain baseline for this layer
        if 0 in data and 0 in data[0]:
            accs0 = [data[0][0][ts][lyr]["avg"]
                     for ts in range(NUM_TIMESTEPS) if lyr in data[0][0].get(ts, {})]
            if accs0:
                y0 = float(np.mean(accs0))
                ax.axhline(y0, color="black", linestyle=":", linewidth=1.0,
                           label="No PT")
                ax.plot(0.0, y0, "ks", markersize=5)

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
                        label=f"PT ep {pt_ep}", markersize=4)

        ax.set_title(f"Layer {lyr}")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0, 1.025)
        ax.grid(True, alpha=0.3)
        if lyr == 0:
            ax.legend(loc="lower right", fontsize=8)
        if lyr >= 4:
            ax.set_xlabel("Pretrain data fraction (of pool)")
        if lyr % 4 == 0:
            ax.set_ylabel("Probe accuracy (avg over timesteps)")

    fig.suptitle("Per-Layer Probe Accuracy vs Pretrain Fraction (2x2x2 fixed_sft)",
                 fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_per_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_accuracy_vs_pt_fraction_by_layer(data, pt_epoch=NUM_PT_EPOCHS):
    """Per-layer accuracy vs PT fraction at a fixed PT epoch."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, NUM_LAYERS))

    # No-pretrain baseline per layer at k=0 (one point)
    for lyr in range(NUM_LAYERS):
        xs, ys = [], []
        # k=0 baseline at x=0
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
            ax.plot(xs, ys, "o-", color=colors[lyr], label=f"Layer {lyr}", markersize=5)

    ax.set_xlabel("Pretrain data fraction (of pool)")
    ax.set_ylabel("Mean probe accuracy (avg over timesteps)")
    ax.set_title(f"Per-Layer Probe Accuracy vs Pretrain Fraction (2x2x2 fixed_sft, PT epoch {pt_epoch})")
    ax.legend(ncol=2, fontsize=8, loc="lower right")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(0, 1.025)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_probe_accuracy_vs_pt_fraction_by_layer.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved: {out}")


def plot_per_timestep(data, pt_epoch=NUM_PT_EPOCHS):
    """9-panel grid (one per PT fraction k=0..8), each showing accuracy vs timestep per layer.

    For k=0 uses the (only) no-pretrain baseline; for k>=1 uses PT epoch `pt_epoch`.
    """
    plt.rcParams.update({"font.size": 10})
    cmap = plt.cm.get_cmap("tab10", NUM_LAYERS)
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
                ax.plot(xs, ys, "o-", color=cmap(lyr), label=f"{lyr}", markersize=4)
        label = "no PT" if k == 0 else f"PT ep {pt_epoch}"
        ax.set_title(f"k={k}/8 ({label})")
        ax.set_ylim(-0.025, 1.025)
        ax.set_xticks(range(0, NUM_TIMESTEPS))
        ax.grid(True, alpha=0.3)
        if k == 0:
            ax.legend(title="Layer", loc="lower left", fontsize=7, ncol=2)
        if k >= 6:
            ax.set_xlabel("Timestep")
        if k % 3 == 0:
            ax.set_ylabel("Probe accuracy")

    fig.suptitle(f"Per-Fraction Probe Accuracy by Layer and Timestep (2x2x2 fixed_sft)",
                 fontsize=14)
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
