"""
Paper-figure version of the fixed_sft probe-vs-GRPO-gain binned analysis.

Regenerates the two binned RQ2 panels for the EMNLP draft (Figure 4) with
paper-clean titles (no "fixed_sft" / "binned" / "leq11" jargon), and prints
the exact correlation numbers used in the text and Table 4.

Source data: claude_{222,333}_fixed_sft/claude_{probe_sweep,inference}_results.csv
Design matches claude_plot_probe_vs_grpo_fixedsft.py (6 equal-count bins).
"""
import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = "${REPO}"
OUTDIR = f"{ROOT}/cubelm_emnlp_new/figures/fixed_sft"
KEY_COLS = ["ratio_k", "pt_epoch"]
LAST_N = 4
N_BINS = 6

CUBES = {
    "2x2x2": dict(num_layers=8,  src=f"{ROOT}/claude_222_fixed_sft",
                  out=f"{OUTDIR}/222_fxsft_probe_grpo_binned.png"),
    "3x3x3": dict(num_layers=16, src=f"{ROOT}/claude_333_fixed_sft",
                  out=f"{OUTDIR}/333_fxsft_probe_grpo_binned.png"),
}


def load_probe(path, num_layers):
    acc = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) >= num_layers - LAST_N:
                key = tuple(int(r[c]) for c in KEY_COLS)
                acc[key].append(float(r["pct_seq_correct_avg"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def load_inference(path):
    sft, grpo = {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[c]) for c in KEY_COLS)
            if r["model_type"] == "sft":
                sft[key] = float(r["overall_acc"])
            elif r["model_type"] == "grpo":
                grpo[key] = float(r["overall_acc"])
    return sft, grpo


def load(cube):
    cfg = CUBES[cube]
    probe = load_probe(f"{cfg['src']}/claude_probe_sweep_results.csv", cfg["num_layers"])
    sft, grpo = load_inference(f"{cfg['src']}/claude_inference_results.csv")
    keys = sorted(set(probe) & set(sft) & set(grpo))
    x = np.array([probe[k] for k in keys])
    sft_a = np.array([sft[k] * 100 for k in keys])
    grpo_a = np.array([grpo[k] * 100 for k in keys])
    gain = grpo_a - sft_a
    return x, sft_a, grpo_a, gain


def report(cube, x, sft_a, grpo_a, gain):
    print(f"\n=== {cube}  (N={len(x)}) ===")
    rp, _ = pearsonr(x, gain); rs, _ = spearmanr(x, gain)
    print(f"  probe -> GRPO gain, all configs : Pearson {rp:+.3f}  Spearman {rs:+.3f}")
    cut = np.sort(x)[len(x) // N_BINS]
    m = x >= cut
    rp2, _ = pearsonr(x[m], gain[m]); rs2, _ = spearmanr(x[m], gain[m])
    print(f"  probe -> GRPO gain, above floor : Pearson {rp2:+.3f}  Spearman {rs2:+.3f}"
          f"   (probe >= {cut:.3f}, N={m.sum()})")
    rps, _ = pearsonr(x, sft_a); rss, _ = spearmanr(x, sft_a)
    rpg, _ = pearsonr(x, grpo_a); rsg, _ = spearmanr(x, grpo_a)
    print(f"  probe -> SFT accuracy           : Pearson {rps:+.3f}  Spearman {rss:+.3f}")
    print(f"  probe -> post-GRPO accuracy     : Pearson {rpg:+.3f}  Spearman {rsg:+.3f}")
    # binned means
    order = np.argsort(x)
    xs, ys = x[order], gain[order]
    groups = np.array_split(np.arange(len(xs)), N_BINS)
    means = [float(ys[ix].mean()) for ix in groups]
    print("  bin mean GRPO gain (pp)         : " + " -> ".join(f"{v:.2f}" for v in means))


def plot_binned(cube, x, gain):
    cfg = CUBES[cube]
    order = np.argsort(x)
    xs, ys = x[order], gain[order]
    groups = np.array_split(np.arange(len(xs)), N_BINS)
    bx = np.array([float(xs[ix].mean()) for ix in groups])
    by = np.array([float(ys[ix].mean()) for ix in groups])
    berr = np.array([float(ys[ix].std(ddof=1) / np.sqrt(len(ix))) for ix in groups])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, gain, s=75, c="#DD8452", marker="^", alpha=0.75,
               edgecolor="none", zorder=2, label="Individual Models")

    # All-configs linear fit (grey dashed, slightly de-emphasized).
    m, b = np.polyfit(x, gain, 1)
    r_p, _ = pearsonr(x, gain)
    xs_fit = np.linspace(x.min() - 0.02, x.max() + 0.02, 50)
    ax.plot(xs_fit, m * xs_fit + b, c="grey", ls="--", lw=1.8, alpha=0.75,
            zorder=3, label=f"Linear Fit, All (r = {r_p:.2f})")

    # Above-floor linear fit — drops the lowest equal-count probe-accuracy bin.
    # Uses the BIN-STRICT definition (drop the full lowest bin, N=34 when len(x)=41,
    # N_BINS=6) so the reported r matches Appendix Table tab:probe_grpo_correlation.
    order = np.argsort(x)
    bin_indices = np.array_split(np.arange(len(x)), N_BINS)
    floor_orig_idx = order[bin_indices[0]]
    mask = np.ones(len(x), dtype=bool)
    mask[floor_orig_idx] = False
    m2, b2 = np.polyfit(x[mask], gain[mask], 1)
    r_p2, _ = pearsonr(x[mask], gain[mask])
    xs_fit2 = np.linspace(x[mask].min() - 0.005, x.max() + 0.02, 50)
    ax.plot(xs_fit2, m2 * xs_fit2 + b2, c="#333333", ls="--", lw=2.0, alpha=0.9,
            zorder=4, label=f"Linear Fit, Above Floor (r = {r_p2:.2f})")

    ax.errorbar(bx, by, yerr=berr, fmt="o-", color="#C44E1B",
                lw=2.8, markersize=13, capsize=5, elinewidth=2.0,
                markeredgecolor="white", markeredgewidth=1.2, zorder=6,
                label="Binned Mean")
    ax.set_xlabel("World-model quality (probe accuracy)", fontsize=18)
    ax.set_ylabel("GRPO gain (percentage points)", fontsize=18)
    ax.set_title(cube.replace("x", "$\\times$"), fontsize=22, fontweight="bold", pad=10)
    ax.tick_params(labelsize=16)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=16, frameon=True, framealpha=0.92)
    ax.set_xlim(x.min() - 0.03, x.max() + 0.03)
    ax.set_ylim(gain.min() - 0.7, gain.max() + 0.7 + 0.18 * (gain.max() - gain.min()))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(cfg["out"], dpi=200)
    plt.close(fig)
    print(f"  saved: {cfg['out']}")


def main():
    for cube in CUBES:
        x, sft_a, grpo_a, gain = load(cube)
        report(cube, x, sft_a, grpo_a, gain)
        plot_binned(cube, x, gain)


if __name__ == "__main__":
    main()
