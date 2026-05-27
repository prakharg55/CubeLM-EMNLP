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


base_dir = "${REPO}"
task = "sft"
pretrained = True
datatype = "full"
for seed in [100, 200, 300, 400, 500]:
    ckpt_name = f"{task}_seed_{seed}_512d_8L_8H"
    if datatype == "full":
        ckpt_name += "_datatype_full"
    elif datatype == "first":
        ckpt_name += "_datatype_first"

    if task == "joint":
        ckpt_name += "_alpha_1.0"
    if pretrained:
        ckpt_name += "_pretrain"

    save_model_name = os.path.join(base_dir, f"ckpts/{ckpt_name}.pt")
    test_data_file = os.path.join(
        base_dir, "data/data222_complete_faces_threshold_2_test_2starts_new_split.csv"
    )
    results_file_name = f"generations/outputs_{ckpt_name}.csv"

    batch_size = 64
    max_length = 50
    vocab_size = len(vocab)
    gpt2_config = GPT2Config(
        vocab_size=vocab_size,
        bos_token_id=vocab_size - 1,
        eos_token_id=vocab_size - 1,
        pad_token_id=vocab_size - 1,
        n_positions=max_length,
        n_embd=512,
        n_layer=8,
        n_head=8,
    )
    model = CubeLM(gpt2_config, task="sft", num_heads=24, num_classes=6)
    state_dict = torch.load(save_model_name, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)
    # model.eval()

    # test2 = AutoModelForCausalLM.from_pretrained(
    #    f"ajyl/{ckpt_name}", trust_remote_code=True
    # )

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model.to(device)
    # test2.to(device)

    dataset, _ = get_data(test_data_file, tokenizer, 40, valid_size=0.0)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    generation_config = GenerationConfig(do_sample=False)

    model.eval()
    # test2.eval()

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
