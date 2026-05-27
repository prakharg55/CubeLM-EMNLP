"""
Parse inference result CSVs for the 2x2x2 fixed_sft experiment and produce plots.

Experiment structure: SFT epochs = 3 (fixed). Varies:
  - Pretrain fraction k/8 (0/8 = no pretrain, 1/8..8/8 = fraction of PT pool)
  - Pretrain epochs N (1..5)
  - SFT vs SFT+GRPO

Reads from: claude_222_fixed_sft/inference_results/{model_name}_test_accuracy.csv
"""
import os
import re
import csv
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "${REPO}/claude_222_fixed_sft/inference_results"
OUT_DIR = "${REPO}/claude_222_fixed_sft"

SFT_EPOCHS = 3
NUM_PT_EPOCHS = 5
RATIOS = {k: k / 8.0 for k in range(9)}  # 0/8..8/8

# Filenames:
# SFT:  sft_fxsft_r0of8_epoch3_test_accuracy.csv
#       sft_fxsft_r{k}of8_pt{N}ep_epoch3_test_accuracy.csv
# GRPO: grpo_sft_fxsft_r0of8_epoch3_grpo_test_accuracy.csv
#       grpo_sft_fxsft_r{k}of8_pt{N}ep_epoch3_grpo_test_accuracy.csv
SFT_0 = re.compile(r"^sft_fxsft_r0of8_epoch\d+_test_accuracy\.csv$")
SFT_K = re.compile(r"^sft_fxsft_r(\d)of8_pt(\d)ep_epoch\d+_test_accuracy\.csv$")
GRPO_0 = re.compile(r"^grpo_sft_fxsft_r0of8_epoch\d+_grpo_test_accuracy\.csv$")
GRPO_K = re.compile(r"^grpo_sft_fxsft_r(\d)of8_pt(\d)ep_epoch\d+_grpo_test_accuracy\.csv$")


def parse_csv(path):
    per_dist = {}
    overall = None
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row[0] == "overall":
                overall = float(row[3])
            else:
                per_dist[int(row[0])] = float(row[3])
    return overall, per_dist


def load_all():
    """Returns {model_type: {(ratio_k, pt_ep): (overall, per_dist)}}.
    pt_ep = 0 for the r0of8 (no pretrain) case."""
    data = {"sft": {}, "grpo": {}}
    for fname in os.listdir(RESULTS_DIR):
        path = os.path.join(RESULTS_DIR, fname)
        if SFT_0.match(fname):
            data["sft"][(0, 0)] = parse_csv(path)
        elif GRPO_0.match(fname):
            data["grpo"][(0, 0)] = parse_csv(path)
        elif m := SFT_K.match(fname):
            data["sft"][(int(m.group(1)), int(m.group(2)))] = parse_csv(path)
        elif m := GRPO_K.match(fname):
            data["grpo"][(int(m.group(1)), int(m.group(2)))] = parse_csv(path)
    return data


def plot_overall_vs_ratio(data):
    """Overall accuracy vs pretrain fraction, SFT vs GRPO, one curve per pretrain epoch."""
    # Narrow aspect (8:5) so the figure renders taller at 0.49\textwidth in the
    # paper — readable text without taking more vertical page space than needed.
    with plt.rc_context({"font.size": 14}):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 5), sharey=True)
        # Flipped gradient: higher epoch = darker viridis tone.
        colors = plt.cm.viridis(np.linspace(0.9, 0.2, NUM_PT_EPOCHS))

        for ax, model_type, title in [(ax1, "sft", f"SFT only (SFT epochs={SFT_EPOCHS})"), (ax2, "grpo", f"SFT + GRPO (SFT epochs={SFT_EPOCHS})")]:
            # r0of8 baseline (no pretrain) as horizontal line
            if (0, 0) in data[model_type]:
                baseline = data[model_type][(0, 0)][0]
                ax.axhline(baseline, color="red", linestyle="--", linewidth=1.5, label="no pretrain (0/8)")
            for pt_ep in range(1, NUM_PT_EPOCHS + 1):
                xs, ys = [], []
                for k in range(1, 9):
                    if (k, pt_ep) in data[model_type]:
                        xs.append(RATIOS[k])
                        ys.append(data[model_type][(k, pt_ep)][0])
                if xs:
                    label = f"{pt_ep} PT epoch" if pt_ep == 1 else f"{pt_ep} PT epochs"
                    ax.plot(xs, ys, "o-", color=colors[pt_ep - 1], label=label, markersize=8, lw=2)
            ax.set_xlabel("Pretrain Fraction (of PT pool)")
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0.05, 1.05)

        ax1.legend(fontsize=15)
        ax1.set_ylabel("Overall Test Accuracy")
        fig.suptitle("2$\\times$2$\\times$2", fontsize=22, fontweight="bold")
        fig.tight_layout()
        out = os.path.join(OUT_DIR, "claude_inference_overall_vs_ratio.png")
        fig.savefig(out, dpi=200)
        print(f"Saved: {out}")


def plot_per_distance(data):
    """Per-distance accuracy vs pretrain fraction at the final pretrain epoch."""
    final_ep = NUM_PT_EPOCHS
    all_dists = set()
    for k in range(1, 9):
        for mt in ["sft", "grpo"]:
            if (k, final_ep) in data[mt]:
                all_dists.update(data[mt][(k, final_ep)][1].keys())
    dists = sorted(all_dists)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(dists)))

    for ax, model_type, title in [(ax1, "sft", f"SFT only (PT ep={final_ep})"), (ax2, "grpo", f"SFT + GRPO (PT ep={final_ep})")]:
        for i, d in enumerate(dists):
            xs, ys = [], []
            for k in range(1, 9):
                if (k, final_ep) in data[model_type]:
                    pd = data[model_type][(k, final_ep)][1]
                    if d in pd:
                        xs.append(RATIOS[k])
                        ys.append(pd[d] * 100)
            if xs:
                ax.plot(xs, ys, "o-", color=colors[i], label=f"dist {d}", markersize=5)
        ax.set_xlabel("Pretrain Fraction (of PT pool)")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        ax.set_xlim(0.05, 1.05)

    ax1.set_ylabel("Accuracy (%)")
    fig.suptitle(f"Per-Distance Accuracy vs Pretrain Fraction (2x2x2 fixed_sft, PT epoch={final_ep})")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_inference_per_distance.png")
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")


def plot_grpo_delta(data):
    """GRPO - SFT improvement delta, curves per pretrain epoch."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_PT_EPOCHS))

    # Baseline delta (no pretrain)
    if (0, 0) in data["sft"] and (0, 0) in data["grpo"]:
        delta = data["grpo"][(0, 0)][0] - data["sft"][(0, 0)][0]
        ax.axhline(delta, color="red", linestyle="--", linewidth=1, label=f"no pretrain Δ={delta:+.3f}")

    for pt_ep in range(1, NUM_PT_EPOCHS + 1):
        xs, ys = [], []
        for k in range(1, 9):
            if (k, pt_ep) in data["sft"] and (k, pt_ep) in data["grpo"]:
                xs.append(RATIOS[k])
                ys.append(data["grpo"][(k, pt_ep)][0] - data["sft"][(k, pt_ep)][0])
        if xs:
            ax.plot(xs, ys, "o-", color=colors[pt_ep - 1], label=f"{pt_ep} PT epochs", markersize=6)

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Pretrain Fraction (of PT pool)")
    ax.set_ylabel("Accuracy Delta (GRPO − SFT)")
    ax.set_title("GRPO Improvement over SFT (2x2x2 fixed_sft)")
    ax.legend()
    ax.set_xlim(0.05, 1.05)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_inference_grpo_delta.png")
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")


def export_csv(data):
    path = os.path.join(OUT_DIR, "claude_inference_results.csv")
    all_dists = set()
    for mt in ["sft", "grpo"]:
        for _, (_, pd) in data[mt].items():
            all_dists.update(pd.keys())
    dists = sorted(all_dists)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_type", "ratio_k", "ratio", "pt_epoch", "overall_acc"] + [f"dist_{d}" for d in dists])
        for mt in ["sft", "grpo"]:
            for (k, pt_ep), (overall, pd) in sorted(data[mt].items()):
                row = [mt, k, RATIOS[k], pt_ep, overall] + [pd.get(d, "") for d in dists]
                w.writerow(row)
    print(f"Saved: {path}")


def main():
    data = load_all()
    expected = 1 + 8 * NUM_PT_EPOCHS  # 41 per model type
    print(f"Loaded: SFT={len(data['sft'])}/{expected}, GRPO={len(data['grpo'])}/{expected}")

    plot_overall_vs_ratio(data)
    plot_per_distance(data)
    plot_grpo_delta(data)
    export_csv(data)


if __name__ == "__main__":
    main()
