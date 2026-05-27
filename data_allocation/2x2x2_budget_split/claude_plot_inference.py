"""
Parse inference result CSVs and produce three key plots:

1. Overall accuracy vs pretrain ratio (SFT vs GRPO, curves per epoch)
2. Per-distance accuracy vs pretrain ratio (SFT vs GRPO, final epoch)
3. GRPO - SFT improvement delta vs pretrain ratio (curves per epoch)

Reads from: claude_222_sweep/inference_results/{model_name}_test_accuracy.csv
"""
import os
import re
import csv
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

RESULTS_DIR = "${REPO}/claude_222_sweep/inference_results"
OUT_DIR = "${REPO}/claude_222_sweep"

NUM_EPOCHS = 5
RATIOS = {k: k / 8.0 for k in range(8)}  # 0/8..7/8

SFT_PATTERN = re.compile(r"^sft_r(\d)of8_epoch(\d)_test_accuracy\.csv$")
GRPO_PATTERN = re.compile(r"^grpo_sft_r(\d)of8_epoch(\d)_grpo_test_accuracy\.csv$")


def parse_csv(path):
    """Return (overall_acc, {distance: accuracy})."""
    per_dist = {}
    overall = None
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if row[0] == "overall":
                overall = float(row[3])
            else:
                per_dist[int(row[0])] = float(row[3])
    return overall, per_dist


def load_all():
    """Returns {model_type: {(ratio_k, epoch): (overall, per_dist)}}."""
    data = {"sft": {}, "grpo": {}}
    for fname in os.listdir(RESULTS_DIR):
        m = SFT_PATTERN.match(fname)
        if m:
            k, ep = int(m.group(1)), int(m.group(2))
            data["sft"][(k, ep)] = parse_csv(os.path.join(RESULTS_DIR, fname))
            continue
        m = GRPO_PATTERN.match(fname)
        if m:
            k, ep = int(m.group(1)), int(m.group(2))
            data["grpo"][(k, ep)] = parse_csv(os.path.join(RESULTS_DIR, fname))
    return data


def plot_overall_vs_ratio(data):
    """Plot 1: overall accuracy vs pretrain ratio, SFT vs GRPO, curves per epoch."""
    # Narrow aspect (8:5) + bigger fonts so the figure is readable at 0.49\textwidth.
    with plt.rc_context({"font.size": 14}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 5), sharey=True)
        # Flipped gradient: higher epoch = darker viridis tone.
        colors = plt.cm.viridis(np.linspace(0.9, 0.2, NUM_EPOCHS))

        for ax, model_type, title in [(ax1, "sft", "SFT only"), (ax2, "grpo", "SFT + GRPO")]:
            for ep in range(1, NUM_EPOCHS + 1):
                xs, ys = [], []
                for k in sorted(RATIOS.keys()):
                    if (k, ep) in data[model_type]:
                        xs.append(RATIOS[k])
                        ys.append(data[model_type][(k, ep)][0])
                if xs:
                    label = f"{ep} PT+SFT epoch" if ep == 1 else f"{ep} PT+SFT epochs"
                    ax.plot(xs, ys, "o-", color=colors[ep - 1], label=label, markersize=8, lw=2)
            ax.set_xlabel("Pretrain Ratio (fraction of D1)")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(-0.05, 0.95)

        ax1.legend(fontsize=15)
        ax1.set_ylabel("Overall Test Accuracy")
        fig.suptitle("2$\\times$2$\\times$2", fontsize=22, fontweight="bold")
        fig.tight_layout()
        out = os.path.join(OUT_DIR, "claude_inference_overall_vs_ratio.png")
        fig.savefig(out, dpi=200)
        print(f"Saved: {out}")


def plot_per_distance(data):
    """Plot 2: per-distance accuracy vs ratio, SFT vs GRPO (final epoch)."""
    final_ep = NUM_EPOCHS
    all_dists = set()
    for k in RATIOS:
        for mt in ["sft", "grpo"]:
            if (k, final_ep) in data[mt]:
                all_dists.update(data[mt][(k, final_ep)][1].keys())
    dists = sorted(all_dists)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(dists)))

    for ax, model_type, title in [(ax1, "sft", f"SFT only (epoch {final_ep})"), (ax2, "grpo", f"SFT + GRPO (epoch {final_ep})")]:
        for i, d in enumerate(dists):
            xs, ys = [], []
            for k in sorted(RATIOS.keys()):
                if (k, final_ep) in data[model_type]:
                    per_dist = data[model_type][(k, final_ep)][1]
                    if d in per_dist:
                        xs.append(RATIOS[k])
                        ys.append(per_dist[d] * 100)
            if xs:
                ax.plot(xs, ys, "o-", color=colors[i], label=f"dist {d}", markersize=5)
        ax.set_xlabel("Pretrain Ratio (fraction of D1)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        ax.set_xlim(-0.05, 0.95)

    ax1.set_ylabel("Accuracy (%)")
    fig.suptitle("Per-Distance Accuracy vs Pretrain Ratio (2x2x2, final epoch)")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_inference_per_distance.png")
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")


def plot_grpo_delta(data):
    """Plot 3: GRPO - SFT improvement delta vs pretrain ratio, curves per epoch."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_EPOCHS))

    for ep in range(1, NUM_EPOCHS + 1):
        xs, ys = [], []
        for k in sorted(RATIOS.keys()):
            if (k, ep) in data["sft"] and (k, ep) in data["grpo"]:
                xs.append(RATIOS[k])
                ys.append(data["grpo"][(k, ep)][0] - data["sft"][(k, ep)][0])
        if xs:
            ax.plot(xs, ys, "o-", color=colors[ep - 1], label=f"Epoch {ep}", markersize=6)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Pretrain Ratio (fraction of D1)")
    ax.set_ylabel("Accuracy Delta (GRPO − SFT)")
    ax.set_title("GRPO Improvement over SFT (2x2x2)")
    ax.legend()
    ax.set_xlim(-0.05, 0.95)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_inference_grpo_delta.png")
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")


def export_csv(data):
    """Single long-format CSV with all results."""
    path = os.path.join(OUT_DIR, "claude_inference_results.csv")
    all_dists = set()
    for mt in ["sft", "grpo"]:
        for _, (_, pd) in data[mt].items():
            all_dists.update(pd.keys())
    dists = sorted(all_dists)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_type", "ratio_k", "ratio", "epoch", "overall_acc"] + [f"dist_{d}" for d in dists])
        for mt in ["sft", "grpo"]:
            for (k, ep), (overall, pd) in sorted(data[mt].items()):
                row = [mt, k, RATIOS[k], ep, overall] + [pd.get(d, "") for d in dists]
                w.writerow(row)
    print(f"Saved: {path}")


def main():
    data = load_all()
    print(f"Loaded: SFT={len(data['sft'])}/40, GRPO={len(data['grpo'])}/40")
    missing_sft = [(k, ep) for k in RATIOS for ep in range(1, NUM_EPOCHS + 1) if (k, ep) not in data["sft"]]
    missing_grpo = [(k, ep) for k in RATIOS for ep in range(1, NUM_EPOCHS + 1) if (k, ep) not in data["grpo"]]
    if missing_sft:
        print(f"Missing SFT: {missing_sft}")
    if missing_grpo:
        print(f"Missing GRPO: {missing_grpo}")

    plot_overall_vs_ratio(data)
    plot_per_distance(data)
    plot_grpo_delta(data)
    export_csv(data)


if __name__ == "__main__":
    main()
