"""
Parse SFT training logs from the 2x2x2 sweep and produce two key plots:

1. Accuracy vs pretrain ratio, with separate curves per epoch
   (shows how optimal ratio shifts with training time)
2. Accuracy vs pretrain ratio, with separate curves per cube distance
   (shows how optimal ratio differs by problem difficulty)

Reads logs from claude_222_sweep/logs/sft_*.log
Each log corresponds to one (ratio, epoch_count) pair.
"""
import os
import re
import csv
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict

LOG_DIR = "${REPO}/claude_222_sweep/logs"
OUT_DIR = "${REPO}/claude_222_sweep"

NUM_EPOCHS = 5
RATIO_LABELS = {
    0: ("0/8", 0.0),
    1: ("1/8", 0.125),
    2: ("2/8", 0.250),
    3: ("3/8", 0.375),
    4: ("4/8", 0.500),
    5: ("5/8", 0.625),
    6: ("6/8", 0.750),
    7: ("7/8", 0.875),
}


def parse_log(log_path):
    """
    Parse a training log and return the LAST validation entry.
    Since each job saves only the final epoch, we want the last
    validation block before the "Epoch N/N complete" marker.

    Returns: {"val_acc": float, "per_dist": {dist: acc}} or None
    """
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

            # When we hit a non-accuracy line after collecting per_dist, finalize
            if current_entry is not None and current_entry["per_dist"]:
                if ("Training Loss" in line and "Validation" not in line) or \
                   "=== Epoch" in line or \
                   "Checkpoint saved" in line:
                    last_entry = current_entry
                    current_entry = None

    # Don't forget last entry
    if current_entry is not None and current_entry["per_dist"]:
        last_entry = current_entry

    return last_entry


def main():
    # Structure: ratio_value -> epoch -> {"val_acc": float, "per_dist": {dist: acc}}
    all_data = {}

    for k_num, (label, ratio_val) in RATIO_LABELS.items():
        all_data[ratio_val] = {"label": label, "epochs": {}}

        for N in range(1, NUM_EPOCHS + 1):
            # Find the log file
            if k_num == 0:
                log_file = os.path.join(LOG_DIR, f"sft_r0of8_{N}ep.log")
            else:
                log_file = os.path.join(LOG_DIR, f"sft_pretrain_r{k_num}of8_{N}ep.log")

            if not os.path.exists(log_file):
                continue

            entry = parse_log(log_file)
            if entry is None:
                print(f"WARN (no validation data): {log_file}")
                continue

            all_data[ratio_val]["epochs"][N] = entry
            print(f"Parsed {label} epoch {N}: val_acc={entry['val_acc']:.4f}")

    # Check we have data
    has_data = any(all_data[r]["epochs"] for r in all_data)
    if not has_data:
        print("No data found. Make sure training has completed and logs exist.")
        return

    ratios_sorted = sorted(all_data.keys())

    # === Plot 1: Overall accuracy vs ratio, per epoch ===
    fig1, ax1 = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, NUM_EPOCHS))

    for ep in range(1, NUM_EPOCHS + 1):
        x_vals = []
        y_vals = []
        for r in ratios_sorted:
            if ep in all_data[r]["epochs"]:
                x_vals.append(r)
                y_vals.append(all_data[r]["epochs"][ep]["val_acc"])
        if x_vals:
            ax1.plot(x_vals, y_vals, "o-", color=colors[ep - 1], label=f"Epoch {ep}", markersize=6)

    ax1.set_xlabel("Pretrain Ratio (fraction of D1)")
    ax1.set_ylabel("Validation Accuracy")
    ax1.set_title("SFT Accuracy vs Pretrain Ratio (2x2x2)")
    ax1.legend()
    ax1.set_xlim(-0.05, 0.95)
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig(os.path.join(OUT_DIR, "claude_accuracy_vs_ratio_by_epoch.png"), dpi=200)
    print(f"Saved: claude_accuracy_vs_ratio_by_epoch.png")

    # === Plot 2: Per-distance accuracy vs ratio (final epoch only) ===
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

        ax2.set_xlabel("Pretrain Ratio (fraction of D1)")
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Accuracy by Distance vs Pretrain Ratio (2x2x2, final epoch)")
        ax2.legend(ncol=2, fontsize=8)
        ax2.set_xlim(-0.05, 0.95)
        ax2.grid(True, alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(os.path.join(OUT_DIR, "claude_accuracy_vs_ratio_by_distance.png"), dpi=200)
        print(f"Saved: claude_accuracy_vs_ratio_by_distance.png")

    # === Export CSV ===
    csv_path = os.path.join(OUT_DIR, "claude_sweep_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ratio", "ratio_label", "epoch", "val_acc"] +
                        [f"dist_{d}" for d in range(1, 21)])
        for r in ratios_sorted:
            label = all_data[r]["label"]
            for ep in sorted(all_data[r]["epochs"].keys()):
                entry = all_data[r]["epochs"][ep]
                row = [r, label, ep, entry["val_acc"]]
                for d in range(1, 21):
                    row.append(entry["per_dist"].get(d, ""))
                writer.writerow(row)
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()
