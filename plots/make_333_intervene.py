"""
Generate 3x3x3 intervention plots in the EXACT same style as the 2x2x2 plots
produced by ${REPO}/intervene_plot.py.

Source data: claude_333_fig4/intervene_333_results_by_distance.csv
(per-distance aggregates already averaged across seeds and timesteps).

Style invariants (matched to 2x2x2 panels pixel-for-pixel):
  - font.size = 18
  - figsize   = (6.5, 4.5)
  - dpi       = 1000   (matches 2x2 image dimensions: 6500x4500)
  - colors    = ["b", "orange", "g"] for FT, PT+FT, Joint
  - single panel per file
  - x-axis: "# of optimal moves away from solved state", ticks 1..10
  - role-based color mapping (not sort-order) so the orange/green assignment
    matches the 2x2 panel regardless of model-name length differences.

Outputs:
  intervene_plots_good_move_acc_333.png
  intervene_plots_diff_prob_sum_target_333.png
"""
import csv
import os
import matplotlib.pyplot as plt


CSV_PATH = "${REPO}/claude_333_fig4/intervene_333_results_by_distance.csv"
OUT_DIR = "${REPO}/cubelm_emnlp_new/figures/intervention"

VARIANT_TO_LABEL = {
    "FT":    "Fine-Tune",
    "PT+FT": "Pre-Train + Fine-Tune",
    "Joint": "Joint Train",
}
ROLE_COLOR = {
    "Fine-Tune":             "b",
    "Pre-Train + Fine-Tune": "orange",
    "Joint Train":           "g",
}
# Plot order matches sort-by-name-length in the 2x2 script:
# FT (shortest name) -> PT+FT -> Joint
PLOT_ORDER = ["Fine-Tune", "Pre-Train + Fine-Tune", "Joint Train"]


def load(csv_path):
    """Return data[label][moves_away] -> dict of metric columns."""
    data = {label: {} for label in VARIANT_TO_LABEL.values()}
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            label = VARIANT_TO_LABEL[row["variant"]]
            d = int(row["moves_away"])
            data[label][d] = row
    return data


def plot_one(data, key, ylabel, out_path):
    plt.rcParams.update({"font.size": 18})
    # figsize chosen so the rotated y-label "Predicted move is good for target (%)"
    # actually fits at font.size=18 (in matplotlib 3.8.4 here, a 6.5x4.5 in figure
    # silently truncates the "(%)"). Same aspect ratio (1.444) as the existing 2x2
    # panel (6.5x4.5), so they render at identical visual size when included at
    # \includegraphics[width=0.47\textwidth, ...] in the paper.
    plt.figure(figsize=(8.125, 5.625))

    for label in PLOT_ORDER:
        xs = sorted(data[label].keys())
        ys = [float(data[label][d][key]) for d in xs]
        if not ys:
            continue
        color = ROLE_COLOR[label]
        plt.plot(xs, ys, label=label, color=color)
        plt.scatter(xs, ys, color=color)

    plt.legend(fontsize=14)
    plt.xlabel("# of optimal moves away from solved state")
    plt.xticks(range(1, 11))
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=1000)
    plt.clf()
    print(f"saved: {out_path}")


def main():
    data = load(CSV_PATH)
    plot_one(data,
             key="Pred move Good for target state %",
             ylabel="Predicted move is good for target (%)",
             out_path=os.path.join(OUT_DIR, "intervene_plots_good_move_acc_333.png"))
    plot_one(data,
             key="Avg diff in prob mass on target-good moves",
             ylabel="$\\Delta$ prob. mass on target-good moves",
             out_path=os.path.join(OUT_DIR, "intervene_plots_diff_prob_sum_target_333.png"))


if __name__ == "__main__":
    main()
