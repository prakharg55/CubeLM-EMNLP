"""
Parse SFT training logs from the "fixed SFT, varying pretrain" experiment.

Plots:
1. Accuracy vs pretrain fraction, with separate curves per pretrain epoch count
2. Accuracy vs pretrain fraction, with separate curves per cube distance

Reads logs from claude_222_fixed_sft/logs/sft_*.log
"""
import os
import re
import csv
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

LOG_DIR = "${REPO}/claude_222_fixed_sft/logs"
OUT_DIR = "${REPO}/claude_222_fixed_sft"

NUM_PT_EPOCHS = 5
SFT_EPOCHS = 3
RATIO_LABELS = {
    0: ("0/8", 0.0),
    1: ("1/8", 0.125),
    2: ("2/8", 0.250),
    3: ("3/8", 0.375),
    4: ("4/8", 0.500),
    5: ("5/8", 0.625),
    6: ("6/8", 0.750),
    7: ("7/8", 0.875),
    8: ("8/8", 1.000),
}


def parse_log(log_path):
    """Parse a training log and return the LAST validation entry."""
    last_entry = None
    current_entry = None

    with open(log_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if "Validation Accuracy:" in line:
                val_acc = float(line.split()[-1])
                current_entry = {"val_acc": val_acc, "per_dist": {}}

            m = re.match(r"\(N=(\d+)\) Seq-level accuracy for distance (\d+): ([\d.]+)", line)
            if m and current_entry is not None:
                dist = int(m.group(2))
                acc = float(m.group(3))
                current_entry["per_dist"][dist] = acc

            if current_entry is not None and current_entry["per_dist"]:
                if ("Training Loss" in line and "Validation" not in line) or \
                   "=== Epoch" in line or \
                   "Checkpoint saved" in line:
                    last_entry = current_entry
                    current_entry = None

    if current_entry is not None and current_entry["per_dist"]:
        last_entry = current_entry

    return last_entry


def main():
    # Structure: ratio_value -> pt_epoch -> {"val_acc": float, "per_dist": {dist: acc}}
    all_data = {}

    for k_num, (label, ratio_val) in RATIO_LABELS.items():
        all_data[ratio_val] = {"label": label, "epochs": {}}

        if k_num == 0:
            # No pretrain, single model
            log_file = os.path.join(LOG_DIR, "sft_r0of8.log")
            if os.path.exists(log_file):
                entry = parse_log(log_file)
                if entry:
                    # Store under all "epochs" so it appears as a flat line
                    for N in range(1, NUM_PT_EPOCHS + 1):
                        all_data[ratio_val]["epochs"][N] = entry
                    print(f"Parsed 0/8 (no pretrain): val_acc={entry['val_acc']:.4f}")
        else:
            for N in range(1, NUM_PT_EPOCHS + 1):
                log_file = os.path.join(LOG_DIR, f"sft_r{k_num}of8_pt{N}ep.log")
                if not os.path.exists(log_file):
                    continue
                entry = parse_log(log_file)
                if entry is None:
                    print(f"WARN (no validation data): {log_file}")
                    continue
                all_data[ratio_val]["epochs"][N] = entry
                print(f"Parsed {label} pt_epoch {N}: val_acc={entry['val_acc']:.4f}")

    has_data = any(all_data[r]["epochs"] for r in all_data)
    if not has_data:
        print("No data found. Make sure training has completed and logs exist.")
        return

    ratios_sorted = sorted(all_data.keys())

    # === Plot 1: Accuracy vs pretrain fraction, per pretrain epoch ===
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_PT_EPOCHS))

    for ep in range(1, NUM_PT_EPOCHS + 1):
        x_vals = []
        y_vals = []
        for r in ratios_sorted:
            if ep in all_data[r]["epochs"]:
                x_vals.append(r)
                y_vals.append(all_data[r]["epochs"][ep]["val_acc"])
        if x_vals:
            ax1.plot(x_vals, y_vals, "o-", color=colors[ep - 1],
                     label=f"PT epoch {ep}" if ep > 0 else "No PT", markersize=6)

    ax1.set_xlabel("Pretrain Fraction (of PT pool)")
    ax1.set_ylabel("Validation Accuracy (after 3 epochs SFT)")
    ax1.set_title("Fixed SFT: Accuracy vs Pretrain Amount (2x2x2)")
    ax1.legend()
    ax1.set_xlim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUT_DIR, "claude_accuracy_vs_pt_fraction.png"), dpi=200)
    print(f"Saved: claude_accuracy_vs_pt_fraction.png")

    # === Plot 2: Per-distance accuracy vs pretrain fraction (best PT epoch) ===
    all_dists = set()
    for r in ratios_sorted:
        epochs = all_data[r]["epochs"]
        if epochs:
            final_ep = max(epochs.keys())
            all_dists.update(epochs[final_ep]["per_dist"].keys())

    plot_dists = sorted(d for d in all_dists if 3 <= d <= 11)
    if plot_dists:
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        colors2 = plt.cm.plasma(np.linspace(0.1, 0.9, len(plot_dists)))

        for i, dist in enumerate(plot_dists):
            x_vals = []
            y_vals = []
            for r in ratios_sorted:
                epochs = all_data[r]["epochs"]
                if epochs:
                    final_ep = max(epochs.keys())
                    if dist in epochs[final_ep]["per_dist"]:
                        x_vals.append(r)
                        y_vals.append(epochs[final_ep]["per_dist"][dist] * 100)
            if x_vals:
                ax2.plot(x_vals, y_vals, "o-", color=colors2[i],
                         label=f"dist {dist}", markersize=5)

        ax2.set_xlabel("Pretrain Fraction (of PT pool)")
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Fixed SFT: Accuracy by Distance vs Pretrain Amount (2x2x2, PT epoch 5)")
        ax2.legend(ncol=2, fontsize=8)
        ax2.set_xlim(-0.05, 1.05)
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(os.path.join(OUT_DIR, "claude_accuracy_vs_pt_fraction_by_distance.png"), dpi=200)
        print(f"Saved: claude_accuracy_vs_pt_fraction_by_distance.png")

    # === Export CSV ===
    csv_path = os.path.join(OUT_DIR, "claude_fixed_sft_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pt_fraction", "pt_label", "pt_epoch", "val_acc"] +
                        [f"dist_{d}" for d in range(1, 12)])
        for r in ratios_sorted:
            label = all_data[r]["label"]
            for ep in sorted(all_data[r]["epochs"].keys()):
                entry = all_data[r]["epochs"][ep]
                row = [r, label, ep, entry["val_acc"]]
                for d in range(1, 12):
                    row.append(entry["per_dist"].get(d, ""))
                writer.writerow(row)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
