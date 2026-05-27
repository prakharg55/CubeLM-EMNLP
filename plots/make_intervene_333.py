"""
Plot 3x3x3 intervention results — workshop paper Figure 3 analog.

Reads per-model JSONs from claude_333_fig4/intervene_results/, groups by
training strategy (FT / PT+FT / Joint), and produces a 2-panel figure
showing intervention success vs cube distance.

This is the direct analog of ${LEGACY_REPO}/final_probes/intervene_plot_final.py
but with 333 model names (sft_seed_*_fig4_d1d2, sft_seed_*_pretrain_fig4_d1d2,
joint_seed_*_fig4_d1d2).

For each X-axis value (moves_away = current-state distance), aggregates samples
across all (init_moves_away, timestep) pairs satisfying init_moves_away - timestep == moves_away.
Aggregation is weighted by sample count.

Usage:
    python3 claude_333_fig4/claude_plot_intervene_333.py
"""
import os
import sys
import glob
import json
import argparse

import matplotlib.pyplot as plt


DEFAULT_DATA_DIR = "${REPO}/claude_333_fig4/intervene_results"
DEFAULT_OUT_DIR = "${REPO}/claude_333_fig4"


def parse_filename(fname):
    """Parse a result JSON filename like:
        sft_seed_200_fig4_d1d2_margin_1.json
        sft_seed_200_pretrain_fig4_d1d2_margin_1.json
        joint_seed_200_fig4_d1d2_margin_1.json
    Returns (base_model, margin) where base_model strips out _seed_<N>_ to be
    aggregated across seeds.
    """
    stem = os.path.basename(fname)[:-5]   # drop ".json"
    if "_margin_" not in stem:
        return None
    model, margin = stem.split("_margin_")
    if "_seed_" not in model:
        return None
    head, rest = model.split("_seed_", maxsplit=1)
    # rest looks like e.g. "200_fig4_d1d2" or "200_pretrain_fig4_d1d2"
    parts = rest.split("_", maxsplit=1)
    if len(parts) != 2:
        return None
    seed_str, base_model_pt2 = parts
    base_model = f"{head}_{base_model_pt2}"
    return base_model, margin


def label_for(base_model):
    if "joint" in base_model:
        return "Joint Train"
    elif "pretrain" in base_model:
        return "Pre-Train + Fine-Tune"
    else:
        return "Fine-Tune"


def aggregate_metric(grouped, key):
    """Given grouped[base_model] = list of result-dicts, return
    base_model -> (xs=[moves_away], ys=[weighted-avg metric])
    """
    out = {}
    for base_model, datas in grouped.items():
        moves_away_store = []
        accuracies = []
        for moves_away in range(1, 12):
            ts_acc = []
            ts_total = []
            for timestep in range(11):
                ima = str(moves_away + timestep)
                ts = str(timestep)
                store = []
                first_total = None
                for data in datas:
                    if ima not in data or ts not in data[ima] or not data[ima][ts]:
                        continue
                    cell = data[ima][ts]
                    if key not in cell:
                        continue
                    store.append(cell[key])
                    if first_total is None:
                        first_total = cell.get("total", 0)
                if store:
                    ts_acc.append(sum(store) / len(store))
                    ts_total.append(first_total or 0)
            if ts_acc and any(t > 0 for t in ts_total):
                weighted = sum(ts_acc[j] * ts_total[j] for j in range(len(ts_total)))
                total_w = sum(ts_total)
                if total_w > 0:
                    moves_away_store.append(moves_away)
                    accuracies.append(weighted / total_w)
        out[base_model] = (moves_away_store, accuracies)
    return out


def plot_one_panel(ax, agg, key, title, ylabel, ylim=None):
    """Plot 1 of the 2 figure panels: lines per training strategy."""
    colors = {"Fine-Tune": "tab:blue",
              "Pre-Train + Fine-Tune": "tab:orange",
              "Joint Train": "tab:green"}
    # Sort base models by length so FT comes first, then Joint, then PT+FT
    for base_model in sorted(agg.keys(), key=len):
        xs, ys = agg[base_model]
        lab = label_for(base_model)
        if not xs:
            continue
        ax.plot(xs, ys, marker="o", label=lab, color=colors.get(lab, "gray"))
    ax.set_xlabel("# of optimal moves away from solved state")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xticks(range(1, 12))
    ax.set_xlim(0.5, 11.5)
    if ylim is not None:
        ax.set_ylim(*ylim)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--out_dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--margin", default="1",
                   help="Restrict to result files with this margin value (default '1').")
    args = p.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"ERROR: data dir not found: {args.data_dir}")
        sys.exit(1)

    grouped = {}
    n_loaded = 0
    for path in sorted(glob.glob(os.path.join(args.data_dir, "*_margin_*.json"))):
        parsed = parse_filename(path)
        if not parsed:
            continue
        base_model, margin = parsed
        if margin != args.margin:
            continue
        with open(path) as f:
            data = json.load(f)
        grouped.setdefault(base_model, []).append(data)
        n_loaded += 1
        print(f"  loaded {os.path.basename(path)} -> base_model={base_model!r}")

    if not grouped:
        print(f"No result JSONs found in {args.data_dir} matching margin={args.margin}")
        sys.exit(1)

    print(f"Loaded {n_loaded} result files across {len(grouped)} training-strategy variants")

    # Build aggregations for both metrics
    KEY_GOOD = "Pred move Good for target state %"
    KEY_DIFF = "Avg diff in prob mass on target-good moves"

    agg_good = aggregate_metric(grouped, KEY_GOOD)
    agg_diff = aggregate_metric(grouped, KEY_DIFF)

    # ==== 2-panel plot (workshop Figure 3 layout) ====
    plt.rcParams.update({"font.size": 14})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    plot_one_panel(
        axes[0], agg_good, KEY_GOOD,
        title="Predicted move is good for target",
        ylabel="Predicted move is good for target (%)",
        ylim=(-0.025, 1.025),
    )
    plot_one_panel(
        axes[1], agg_diff, KEY_DIFF,
        title="Δ probability mass on target-good moves",
        ylabel="Δ prob. mass on target-good moves",
        ylim=None,  # auto for diff metric
    )
    fig.suptitle("3x3x3 Intervention (workshop Figure 3 analog, fig4 d1d2 variants)",
                 fontsize=14, y=1.02)
    fig.tight_layout()

    out_path = os.path.join(args.out_dir, f"claude_intervene_333_margin_{args.margin}.png")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
