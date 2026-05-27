import os
import csv
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from transformers import (
    GPT2Config,
    GenerationConfig,
    AutoModelForCausalLM,
)
from cubeLM import CubeLM
from cubeLM.tokenizer import vocab, hf_tokenizer as tokenizer
from cubeLM.utils import get_data
from RL.RL_functions import solved_prompt


def load_ckpt(ckpt_dir):
    dirs = os.listdir(ckpt_dir)
    ckpt_num = max([
        int(d.replace("checkpoint-", "")) for d in dirs if d.startswith("checkpoint-")
    ])
    ckpt_dir = os.path.join(ckpt_dir, f"checkpoint-{ckpt_num}")
    print(f"Loading checkpoint from {ckpt_dir}")
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir)
    return model


base_dir = "${REPO}"
ckpt_dir = os.path.join(base_dir, "ckpts")
task = "joint"
pretrained = False
_datatype_str = ""
_task_str = task
if pretrained:
    _datatype_str = "_datatype_first_pretrain"
    _task_str = "sft"

_joint_str = ""
if task == "joint":
    _joint_str = "_alpha_1.0"
for seed in [200, 300, 400, 500]:
    ckpt_name = (
        f"grpo_{_task_str}_seed_{seed}_512d_8L_8H{_datatype_str}{_joint_str}_batchsize_256_lr_1e-05"
    )
    _ckpt_dir = os.path.join(ckpt_dir, f"grpo/{ckpt_name}")
    test_data_file = os.path.join(
        base_dir, "data/data222_complete_faces_threshold_2_test_2starts_new_split.csv"
    )

    if pretrained:
        _result_filename = ckpt_name.replace("_datatype_first", "")
    _result_filename = ckpt_name.replace("_batchsize_256_lr_1e-05", "")
    results_file_name = f"generations/outputs_{_result_filename}.csv"

    batch_size = 64
    max_length = 50
    vocab_size = len(vocab)
    model = load_ckpt(_ckpt_dir)
    model.eval()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)

    dataset, _ = get_data(test_data_file, tokenizer, 40, valid_size=0.0)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    generation_config = GenerationConfig(do_sample=False)

    model.eval()

    with open(results_file_name, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["scramble", "solution"])

        for input_ids, attention_mask, cube_states, scrambles in tqdm(dataloader):

            input_ids = input_ids[:, :24].to(device)
            attention_mask = attention_mask[:, :24].to(device)
            generated_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=20,
                generation_config=generation_config,
            )
            generated_text = tokenizer.batch_decode(
                generated_ids, skip_special_tokens=True
            )
            for idx, text in enumerate(generated_text):
                predicted_solution = " ".join(text.split()[24:])
                writer.writerow([scrambles[idx], predicted_solution])
