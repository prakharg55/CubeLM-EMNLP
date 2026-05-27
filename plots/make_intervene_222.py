import matplotlib.pyplot as plt
import json
import os
import glob


def main(data_dir, key, output_path):
    plt.rcParams.update({"font.size": 18})
    colors = ["b", "orange", "g"]
    plt.figure(figsize=(6.5, 4.5))

    grouped_base_models = dict()
    for data_path in glob.glob(os.path.join(data_dir, "*.json")):
        model, margin = os.path.basename(data_path)[:-5].split("_margin_")
        data = json.load(open(data_path))
        base_model = os.path.basename(data_path)[:-5].split("_seed_")[0]
        seed, base_model_pt2 = (
            os.path.basename(data_path)[:-5].split("_seed_")[1].split("_", maxsplit=1)
        )
        base_model += "_" + base_model_pt2
        if base_model in grouped_base_models:
            grouped_base_models[base_model].append(data)
        else:
            grouped_base_models[base_model] = [data]

    k = 0
    for base_model in sorted(list(grouped_base_models.keys()), key=len):
        model, margin = base_model.split("_margin_")
        moves_away_store = []
        accuracies = []
        for moves_away in range(1, 12):
            timestep_avg_acc = []
            timestep_avg_total = []
            for timestep in range(11):
                store = []
                for data in grouped_base_models[base_model]:
                    try:
                        store.append(data[str(moves_away + timestep)][str(timestep)][key])
                        total = data[str(moves_away + timestep)][str(timestep)]["total"]
                    except:
                        pass
                if len(store) > 0:
                    timestep_avg_acc.append(sum(store) / len(store))
                    timestep_avg_total.append(total)
            if len(timestep_avg_acc) > 0:
                moves_away_store.append(moves_away)
                accuracies.append(
                    sum(
                        [
                            timestep_avg_acc[j] * timestep_avg_total[j]
                            for j in range(len(timestep_avg_total))
                        ]
                    )
                    / sum(timestep_avg_total)
                )
        if accuracies:
            if "joint" in base_model:
                label = "Joint Train"
            elif "pretrain" in base_model:
                label = "Pre-Train + Fine-Tune"
            else:
                label = "Fine-Tune"
            plt.plot(moves_away_store, accuracies, label=label, color=colors[k])
            plt.scatter(moves_away_store, accuracies, color=colors[k])
        k += 1

    plt.legend(fontsize=14)
    plt.xlabel("# of optimal moves away from solved state")
    plt.xticks(range(1, 11))
    plt.ylabel("Intervention success rate")
    plt.tight_layout()
    plt.savefig(output_path, dpi=1000)
    plt.clf()


if __name__ == "__main__":
    data_dir = "/home/path/intervene_results_final" # output directory with results from intervene script
    key = "Pred move Good for target state %"
    output_path = "/home/path/intervene_plots_good_move_acc.png"
    main(data_dir, key, output_path)