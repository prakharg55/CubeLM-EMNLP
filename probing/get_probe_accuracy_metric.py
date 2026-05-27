import os
import pandas as pd
import matplotlib.pyplot as plt

paths = [
    "intermediate_states_results_<user>_models_333_bell2_pretrain.csv",
    "intermediate_states_results_<user>_models_333_bell2_sft.csv",
]
out = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_bell2.png"

base = "${LEGACY_REPO}/final_probes"
key = "% sequence correct on average"
n_last = 4

plt.figure()

for fname in paths:
    path = os.path.join(base, fname)
    print(fname)

    df = pd.read_csv(path)
    df = df[df["layer"] >= (df.groupby("model")["layer"].transform("max") - n_last + 1)]

    scores = (
        df.groupby("model")[key]
        .mean()
        .mul(100)
        .round(2)
        .reset_index(name="score")
    )

    scores.to_csv("model_lastNlayer_score.csv", index=False)
    print(scores.sort_values("score", ascending=False).to_string(index=False))
    print()

    x = range(len(scores))
    # label = os.path.splitext(fname)[0]
    
    if "pretrain" in fname:
        label = "pretrain only"
    elif "sft" in fname:
        label = "pretrain + sft"
    elif "grpo" in fname:
        label = "grpo"
    else:
        label = label = os.path.splitext(fname)[0]
    
    plt.plot(x, scores["score"], marker="o", label=label)  # same color per file
    plt.xticks(x, scores["model"], rotation=30, ha="right")

plt.xlabel("Pretrain : SFT ratio")
plt.ylabel(f"mean {key} (last {n_last} layers)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(out, dpi=200)
print("Saved:", out)
