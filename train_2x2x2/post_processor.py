from itertools import groupby
from pytwisty_moves import apply_moves
from tqdm import tqdm
import torch
import json

max_additional_moves = 4

pretrained = False
#for task in ["sft", "joint"]:
grpo = True
for task in ["sft", "joint"]:
    #for data_type in ["full", "first"]:
    for data_type in ["first"]:
        for seed in tqdm([100, 200, 300, 400, 500]):

            inference_file = f"generations/outputs_{task}_seed_{seed}_512d_8L_8H"
            if grpo:
                inference_file = f"generations/outputs_grpo_{task}_seed_{seed}_512d_8L_8H"

            if data_type == "full":
                inference_file += "_datatype_full"
            elif data_type == "first":
                inference_file += "_datatype_first"

            if task == "joint":
                inference_file += "_alpha_1.0"

            if pretrained:
                inference_file += "_pretrain"

            inference_file += ".csv"
            print(inference_file)
            test_file = "data/data222_complete_faces_threshold_2_test_2starts_new_split.csv"
            
            test_data = dict()
            with open(test_file) as file:
                for line in file:
                    line = line.strip()
                    scramble, solution = line.split(",")
                    if scramble == "scramble":
                        continue
                    scramble = "".join(scramble.lower().split())
                    solution = "".join(solution.split())
                    test_data[scramble] = solution
            
            
            def get_opt_sol_len(scramble):
                return len(["".join(g) for _, g in groupby(test_data[scramble])])
            
            
            data = dict()
            for i in ["Overall"] + list(map(str, list(range(3, 12)))):
                data[i] = {}
                for j in range(max_additional_moves):
                    data[i][f"solved+{j}"] = 0
                data[i]["total"] = 0
            
            with open(inference_file) as file:
                for line in file:
                    line = line.strip()
                    scramble, pred_sol = line.split(",")
                    if scramble == "scramble":
                        continue
                    scramble = "".join(scramble.lower().split())
                    pred_sol = "".join([x for x in pred_sol if x.isupper()])
            
                    if " " in scramble:
                        scramble = "".join(scramble.split())
                    if " " in pred_sol:
                        pred_sol = "".join([x for x in pred_sol.split() if x.isupper()])
            
                    opt_sol_len = get_opt_sol_len(scramble)
            
                    data[str(opt_sol_len)]["total"] += 1
                    data["Overall"]["total"] += 1
            
                    pred_moves = ["".join(g) for _, g in groupby(pred_sol)]
            
                    j = 0
                    while j < len(pred_moves):
                        if len(pred_moves[j]) > 3:
                            pred_moves.insert(j + 1, pred_moves[j][3:])
                            pred_moves[j] = pred_moves[j][:3]
                        j += 1
            
                    if apply_moves(scramble, pred_moves) != "uuuurrrrffffddddllllbbbb":
                        continue
            
                    pred_sol_len = len(pred_moves)
            
                    for i in range(max_additional_moves):
                        if pred_sol_len <= opt_sol_len + i:
                            data[str(opt_sol_len)][f"solved+{i}"] += 1
                            data["Overall"][f"solved+{i}"] += 1
            
            
            for i in data:
                for j in range(max_additional_moves):
                    if data[i]["total"] == 0:
                        continue
                    data[i][f"solved+{j}"] = (data[i][f"solved+{j}"] * 100) / data[i]["total"]
            
            # torch.save(data, 'fig1_data.pth')
            json_object = json.dumps(data, indent=4)
            with open(f"{inference_file[:-4]}_accuracies.json", "w") as outfile:
                outfile.write(json_object)
            
