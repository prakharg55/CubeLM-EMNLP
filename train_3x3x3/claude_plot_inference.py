"""
Parse inference result CSVs for the 3x3x3 Figure 4 experiment and produce plots.

Experiment structure: 5 seeds × 3 training variants × {pre-GRPO, post-GRPO}
Training variants on D1:
  - SFT(D1)       → post-GRPO: SFT+GRPO(D2)
  - PT+SFT(D1)    → post-GRPO: PT+SFT+GRPO(D2)
  - Joint(D1)     → post-GRPO: Joint+GRPO(D2)

Additional reference: D1∪D2-trained models (no GRPO), for comparison.

Reads from: claude_333_fig4/inference_results/{model_name}_test_accuracy.csv
"""
import os
import re
import csv
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "${REPO}/claude_333_fig4/inference_results"
OUT_DIR = "${REPO}/claude_333_fig4"

SEEDS = [100, 200, 300, 400, 500]

# Filename patterns
# D1 models (pre-GRPO):
#   sft_seed_{seed}_fig4_d1_test_accuracy.csv
#   sft_seed_{seed}_pretrain_fig4_d1_test_accuracy.csv
#   joint_seed_{seed}_fig4_d1_test_accuracy.csv
# D1∪D2 models (reference, no GRPO):
#   sft_seed_{seed}_fig4_d1d2_test_accuracy.csv
#   sft_seed_{seed}_pretrain_fig4_d1d2_test_accuracy.csv
#   joint_seed_{seed}_fig4_d1d2_test_accuracy.csv
# GRPO models (on D1 variants only):
#   grpo_sft_seed_{seed}_fig4_d1_grpo_test_accuracy.csv
#   grpo_sft_seed_{seed}_pretrain_fig4_d1_grpo_test_accuracy.csv
#   grpo_joint_seed_{seed}_fig4_d1_grpo_test_accuracy.csv

VARIANTS = ["sft_d1", "ptsft_d1", "joint_d1"]
VARIANT_LABELS = {
    "sft_d1": "SFT(D1)",
    "ptsft_d1": "PT+SFT(D1)",
    "joint_d1": "Joint(D1)",
}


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


def classify(fname):
    """Return (variant, seed, stage, data_split) or None.
    variant in {sft, ptsft, joint}; stage in {base, grpo, grpo_3ep}; data_split in {d1, d1d2}.
    grpo_3ep is folded into grpo in load_all() — taking precedence over 1-ep when both exist."""
    base = fname.replace("_test_accuracy.csv", "")
    # GRPO 3-epoch (matched first because more specific)
    m = re.match(r"^grpo_sft_seed_(\d+)_fig4_d1_grpo_3ep$", base)
    if m:
        return ("sft_d1", int(m.group(1)), "grpo_3ep")
    m = re.match(r"^grpo_sft_seed_(\d+)_pretrain_fig4_d1_grpo_3ep$", base)
    if m:
        return ("ptsft_d1", int(m.group(1)), "grpo_3ep")
    m = re.match(r"^grpo_joint_seed_(\d+)_fig4_d1_grpo_3ep$", base)
    if m:
        return ("joint_d1", int(m.group(1)), "grpo_3ep")
    # GRPO 1-epoch
    m = re.match(r"^grpo_sft_seed_(\d+)_fig4_d1_grpo$", base)
    if m:
        return ("sft_d1", int(m.group(1)), "grpo")
    m = re.match(r"^grpo_sft_seed_(\d+)_pretrain_fig4_d1_grpo$", base)
    if m:
        return ("ptsft_d1", int(m.group(1)), "grpo")
    m = re.match(r"^grpo_joint_seed_(\d+)_fig4_d1_grpo$", base)
    if m:
        return ("joint_d1", int(m.group(1)), "grpo")
    # Base (D1)
    m = re.match(r"^sft_seed_(\d+)_fig4_d1$", base)
    if m:
        return ("sft_d1", int(m.group(1)), "base")
    m = re.match(r"^sft_seed_(\d+)_pretrain_fig4_d1$", base)
    if m:
        return ("ptsft_d1", int(m.group(1)), "base")
    m = re.match(r"^joint_seed_(\d+)_fig4_d1$", base)
    if m:
        return ("joint_d1", int(m.group(1)), "base")
    # D1∪D2 reference
    m = re.match(r"^sft_seed_(\d+)_fig4_d1d2$", base)
    if m:
        return ("sft_d1d2", int(m.group(1)), "ref")
    m = re.match(r"^sft_seed_(\d+)_pretrain_fig4_d1d2$", base)
    if m:
        return ("ptsft_d1d2", int(m.group(1)), "ref")
    m = re.match(r"^joint_seed_(\d+)_fig4_d1d2$", base)
    if m:
        return ("joint_d1d2", int(m.group(1)), "ref")
    return None


def load_all():
    data = {}  # {(variant, stage): {seed: (overall, per_dist)}}
    for fname in os.listdir(RESULTS_DIR):
        cls = classify(fname)
        if cls is None:
            continue
        variant, seed, stage = cls
        data.setdefault((variant, stage), {})[seed] = parse_csv(os.path.join(RESULTS_DIR, fname))

    # Fold grpo_3ep into grpo: 3-ep takes precedence per-seed; 1-ep fills in for seeds without 3-ep.
    for v in VARIANTS:
        ep1 = data.get((v, "grpo"), {})
        ep3 = data.get((v, "grpo_3ep"), {})
        if ep1 or ep3:
            merged = {**ep1, **ep3}
            data[(v, "grpo")] = merged
            ep3_seeds = sorted(ep3.keys())
            ep1_only_seeds = sorted(set(ep1) - set(ep3))
            print(f"  GRPO[{v}]: 3ep seeds={ep3_seeds}  1ep-fallback seeds={ep1_only_seeds}")
        data.pop((v, "grpo_3ep"), None)
    return data


def agg(entries):
    """Return (mean, std, n) over overall accuracies."""
    vals = np.array([e[0] for e in entries.values()])
    return vals.mean(), vals.std(), len(vals)


def plot_overall_bars(data):
    """Bar chart: mean±std overall accuracy per variant, base vs GRPO."""
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(VARIANTS))
    width = 0.35

    base_mean, base_err, grpo_mean, grpo_err = [], [], [], []
    for v in VARIANTS:
        b = data.get((v, "base"), {})
        g = data.get((v, "grpo"), {})
        if b:
            m, s, _ = agg(b)
            base_mean.append(m); base_err.append(s)
        else:
            base_mean.append(0); base_err.append(0)
        if g:
            m, s, _ = agg(g)
            grpo_mean.append(m); grpo_err.append(s)
        else:
            grpo_mean.append(0); grpo_err.append(0)

    ax.bar(x - width/2, base_mean, width, yerr=base_err, label="Before GRPO (D1 only)", capsize=4, color="#4C72B0")
    ax.bar(x + width/2, grpo_mean, width, yerr=grpo_err, label="After GRPO (on D2)", capsize=4, color="#DD8452")

    # Reference lines for D1∪D2 models
    for i, v in enumerate(VARIANTS):
        ref_key = v.replace("_d1", "_d1d2")
        if (ref_key, "ref") in data:
            m, _, _ = agg(data[(ref_key, "ref")])
            ax.axhline(m, color="green", linestyle=":", linewidth=1, alpha=0.5)
            if i == 0:
                ax.plot([], [], "g:", label="D1∪D2 reference (no GRPO)")

    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS[v] for v in VARIANTS])
    ax.set_ylabel("Overall Test Accuracy")
    ax.set_title("3x3x3 Figure 4: GRPO impact by training variant (mean ± std over 5 seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_inference_overall_bars.png")
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")


def plot_per_distance(data):
    """Per-distance accuracy, one subplot per variant, bars for base vs GRPO."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, v in zip(axes, VARIANTS):
        base_dists, grpo_dists = {}, {}
        if (v, "base") in data:
            for d in sorted({d for e in data[(v, "base")].values() for d in e[1]}):
                vals = [e[1][d] for e in data[(v, "base")].values() if d in e[1]]
                base_dists[d] = (np.mean(vals), np.std(vals))
        if (v, "grpo") in data:
            for d in sorted({d for e in data[(v, "grpo")].values() for d in e[1]}):
                vals = [e[1][d] for e in data[(v, "grpo")].values() if d in e[1]]
                grpo_dists[d] = (np.mean(vals), np.std(vals))

        dists = sorted(set(base_dists.keys()) | set(grpo_dists.keys()))
        x = np.arange(len(dists))
        width = 0.4
        bm = [base_dists.get(d, (0, 0))[0] * 100 for d in dists]
        be = [base_dists.get(d, (0, 0))[1] * 100 for d in dists]
        gm = [grpo_dists.get(d, (0, 0))[0] * 100 for d in dists]
        ge = [grpo_dists.get(d, (0, 0))[1] * 100 for d in dists]

        ax.bar(x - width/2, bm, width, yerr=be, label="Before GRPO", capsize=3, color="#4C72B0")
        ax.bar(x + width/2, gm, width, yerr=ge, label="After GRPO", capsize=3, color="#DD8452")
        ax.set_xticks(x)
        ax.set_xticklabels(dists)
        ax.set_xlabel("Gold distance")
        ax.set_title(VARIANT_LABELS[v])
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend()

    axes[0].set_ylabel("Accuracy (%)")
    fig.suptitle("3x3x3 Figure 4: Per-distance accuracy before vs after GRPO")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "claude_inference_per_distance.png")
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")


def plot_fig4_lineplot(data):
    """Workshop paper Figure 4 style: 9 lines on a single panel showing per-distance accuracy.
    Color encodes training strategy (FT=blue, Joint=green, PT+FT=orange).
    Line style + marker encodes data variant: D1 only (dotted, x), D1∪D2 (dashed, o), D1+GRPO (solid, *).

    Styling is matched to the 2x2x2 workshop PDF (accuracies_with_grpo.pdf, cropped):
    figure size 7.22x4 in (same as the 2x2x2 PDF after trimming its legend), axes
    positioned so plot dimensions match the 2x2x2 reference exactly, default font
    sizes, spines on all four sides, CSS blue/green/orange line colors, no grid.
    The legend is placed INSIDE the plot at upper right (the empty region of the
    decay curves) with enlarged font for readability."""
    fig, ax = plt.subplots(figsize=(7.22, 4))
    # Plot area set to same absolute size as the (trimmed) 2x2x2 PDF plot area
    # (6.18 x 3.28 in, aspect 1.886).
    fig.subplots_adjust(left=0.097, right=0.953, top=0.964, bottom=0.145)

    # Colors sampled directly from the 2x2x2 reference PDF
    # (figures/accuracies_with_grpo.pdf): CSS-named "blue", "green", "orange".
    color_map = {"sft": "#0000ff", "joint": "#008000", "ptsft": "#ffa500"}

    # (data_key, family, label, linestyle, marker) — order matches workshop legend
    LINE_CONFIGS = [
        # FT (blue)
        (("sft_d1", "base"),    "sft",   r"FT($\mathcal{D}_1$)",                         ":",  "x"),
        (("sft_d1d2", "ref"),   "sft",   r"FT($\mathcal{D}_1 \cup \mathcal{D}_2$)",      "--", "o"),
        (("sft_d1", "grpo"),    "sft",   r"FT($\mathcal{D}_1$) + GRPO($\mathcal{D}_2$)", "-",  "*"),
        # Joint (green)
        (("joint_d1", "base"),  "joint", r"Joint($\mathcal{D}_1$)",                         ":",  "x"),
        (("joint_d1d2", "ref"), "joint", r"Joint($\mathcal{D}_1 \cup \mathcal{D}_2$)",      "--", "o"),
        (("joint_d1", "grpo"),  "joint", r"Joint($\mathcal{D}_1$) + GRPO($\mathcal{D}_2$)", "-",  "*"),
        # Pretrain+FT (orange)
        (("ptsft_d1", "base"),  "ptsft", r"Pretrain+FT($\mathcal{D}_1$)",                         ":",  "x"),
        (("ptsft_d1d2", "ref"), "ptsft", r"Pretrain+FT($\mathcal{D}_1 \cup \mathcal{D}_2$)",      "--", "o"),
        (("ptsft_d1", "grpo"),  "ptsft", r"Pretrain+FT($\mathcal{D}_1$) + GRPO($\mathcal{D}_2$)", "-",  "*"),
    ]

    for key, family, label, ls, marker in LINE_CONFIGS:
        if key not in data:
            continue
        entries = data[key]
        # Aggregate per-distance accuracy across seeds (mean)
        per_dist_lists = {}
        for _seed, (_overall, per_dist) in entries.items():
            for d, acc in per_dist.items():
                per_dist_lists.setdefault(d, []).append(acc)
        dists = sorted(per_dist_lists.keys())
        means = [100 * np.mean(per_dist_lists[d]) for d in dists]
        ax.plot(dists, means,
                color=color_map[family], linestyle=ls, marker=marker,
                markersize=6, linewidth=1.5, label=label)

    ax.set_xlabel("Cube Distance From Solved", fontsize=16)
    ax.set_ylabel("Accuracy", fontsize=16)
    ax.set_ylim(-5, 105)
    ax.tick_params(labelsize=14)
    # Legend inside the plot, upper right (empty region after the decay curves
    # have descended). Enlarged font for readability when the figure is rendered
    # at ~0.49\textwidth in the paper.
    ax.legend(loc="upper right", fontsize=12, frameon=True)
    ax.grid(False)
    # Do NOT call tight_layout(): it would override the manual subplots_adjust above.
    out = os.path.join(OUT_DIR, "claude_inference_fig4_lineplot.png")
    # Save at exact figsize (no bbox_inches="tight") to preserve the 10x4 in canvas
    # that matches the 2x2x2 PDF dimensions.
    fig.savefig(out, dpi=200)
    print(f"Saved: {out}")


def export_csv(data):
    path = os.path.join(OUT_DIR, "claude_inference_results.csv")
    all_dists = set()
    for _, entries in data.items():
        for _, (_, pd) in entries.items():
            all_dists.update(pd.keys())
    dists = sorted(all_dists)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "stage", "seed", "overall_acc"] + [f"dist_{d}" for d in dists])
        for (variant, stage), entries in sorted(data.items()):
            for seed, (overall, pd) in sorted(entries.items()):
                row = [variant, stage, seed, overall] + [pd.get(d, "") for d in dists]
                w.writerow(row)
    print(f"Saved: {path}")


def main():
    data = load_all()
    summary = {k: len(v) for k, v in data.items()}
    print(f"Loaded groups: {summary}")

    plot_fig4_lineplot(data)
    plot_overall_bars(data)
    plot_per_distance(data)
    export_csv(data)


if __name__ == "__main__":
    main()
