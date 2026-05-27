"""
3x3x3 GRPO training for Figure 4.
Adapted from trl_grpo/train_333.py.
3 epochs (matching workshop paper), max_completion=26 (full dist 1-20 data).
"""
import os
import argparse
import json
import random
from itertools import groupby

import numpy as np
import torch

from transformers import (
    GPT2LMHeadModel,
    GPT2Config,
    EarlyStoppingCallback,
    PreTrainedTokenizerFast,
    TrainerCallback,
    set_seed,
)

from cubeLM.tokenizer import get_tokenizer
from datasets import load_dataset, DatasetDict
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from trl import GRPOConfig, GRPOTrainer
from collections import defaultdict
from moves_333 import apply_moves, apply_move

BASE_DIR = "${REPO}"

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=1423)
parser.add_argument("--patience", type=int, default=9999)
parser.add_argument("--model_name", type=str)
parser.add_argument("--per_device_train_batch_size", type=int, default=256)
parser.add_argument("--learning_rate", type=float, default=1e-5)
parser.add_argument("--loss_type", type=str, default="dr_grpo")
parser.add_argument("--train_data_file", type=str,
                    default="${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split_d2.csv")
parser.add_argument("--num_train_epochs", type=int, default=1,
                    help="Number of GRPO epochs. Default 1 (current behavior). Set to 3 for workshop-paper-comparable.")
parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                    help="Explicit path to a checkpoint dir to resume from. Overrides the auto-detect-in-output_dir logic. "
                         "Use this when extending training from a checkpoint that lives in a different output_dir "
                         "(e.g., resuming a 3-epoch run from a 1-epoch run's checkpoint-NNNN).")
parser.add_argument("--exp_suffix", type=str, default="",
                    help="Suffix appended to save_model_name and run_name/output_dir. "
                         "Used to disambiguate variant runs (e.g., '_3ep' for 3-epoch extension).")
args = parser.parse_args()

patience = args.patience
per_device_train_batch_size = args.per_device_train_batch_size
learning_rate = args.learning_rate
loss_type = args.loss_type

tokenizer, vocab = get_tokenizer("333")

os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
os.environ["MASTER_PORT"] = str(20000 + (os.getpid() % 40000))
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["WANDB_DISABLED"] = "true"

model_name = args.model_name
exp_suffix = args.exp_suffix
save_model_name = f"${REPO}/ckpts/grpo/{model_name.split('/')[-1]}_grpo{exp_suffix}"
train_data_file = args.train_data_file
run_name = f"{loss_type}_{model_name.split('/')[-1]}_batchsize_{per_device_train_batch_size}_lr_{learning_rate}{exp_suffix}"
max_length = 80

vocab_size = len(vocab)
model = GPT2LMHeadModel.from_pretrained(model_name, trust_remote_code=True)
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
model.to(device)

seed_value = args.seed
random.seed(seed_value)
np.random.seed(seed_value)
torch.manual_seed(seed_value)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed_value)
set_seed(seed_value)


def tokenize_text(examples):
    texts = [
        scramble.lower() + " " + (solution or "")
        for scramble, solution in zip(examples["scramble"], examples["solution"])
    ]
    tokenized = tokenizer(texts, padding="max_length", max_length=max_length)
    tokenized["labels"] = tokenized["input_ids"].copy()
    tokenized["prompt"] = [scramble.lower() for scramble in examples["scramble"]]
    tokenized["completion"] = examples["solution"]
    return tokenized


dataset = load_dataset("csv", data_files=train_data_file)
dataset = dataset.map(tokenize_text, batched=True)
dataset = dataset.shuffle()

train_test_split = dataset["train"].train_test_split(test_size=0.0003)
dataset = DatasetDict(
    {"train": train_test_split["train"], "test": train_test_split["test"]}
)


possible_moves = ['R', 'RR', 'RRR', 'U', 'UU', 'UUU', 'F', 'FF', 'FFF', 'L', 'LL', 'LLL', 'B', 'BB', 'BBB', 'D', 'DD', 'DDD']


def solved_prompt(prompt):
    moves = ["".join(g) for _, g in groupby(prompt[54:])]
    moves = [m[i:i+3] for m in moves for i in range(0, len(m), 3)]
    state = apply_moves(prompt[:54], moves)
    if state.lower() == "uuuuuuuuurrrrrrrrrfffffffffdddddddddlllllllllbbbbbbbbb":
        return True
    else:
        return False


def reward_func_2(prompts, completions, **kwargs):
    rewards = []
    for prompt, completion in zip(prompts, completions):
        total_reward = 0
        scramble = prompt.replace(" ", "").strip()
        moves = []
        for move in completion.strip().split():
            if move in possible_moves:
                moves.append(move)
            else:
                break
        moves = "".join(moves)
        if solved_prompt(scramble + moves):
            total_reward += 1

        rewards.append(total_reward)
    return rewards


class TestGenerationCallback(TrainerCallback):
    def on_evaluate(self, args, state, control, **kwargs):
        model = kwargs["model"]
        per_dist_correct = defaultdict(int)
        per_dist_total = defaultdict(int)
        model.eval()
        with torch.no_grad():
            c=0
            for i, example in enumerate(dataset['test']):
                c+=1
                input_ids = example['input_ids'][:len(example['scramble'].split())]
                attention_mask = example['attention_mask'][:len(input_ids)]
                input_ids = torch.tensor([input_ids], device=model.device)
                attention_mask = torch.tensor([attention_mask], device=model.device)
                generated_ids = model.generate(input_ids, attention_mask=attention_mask, max_length=max_length)
                actual = example['solution']
                solution = tokenizer.decode(generated_ids[0][len(input_ids[0]):], skip_special_tokens=True)

                if c<=5:
                    print('scramble:', example['scramble'])
                    print('actual:', example['solution'])
                    print('predicted:', solution)
                    print()

                actual=actual.split()
                solution=solution.split()
                scramble=example['scramble'].split()

                moves=[]
                for move in solution:
                    if move in possible_moves:
                        moves.append(move)
                    else:
                        break
                moves = "".join(moves)
                scramble=''.join(scramble)
                if solved_prompt(scramble + moves):
                    per_dist_correct[len(actual)]+=1
                per_dist_total[len(actual)]+=1

        metrics = {
            'validation_accuracy': sum(list(per_dist_correct.values()))/sum(list(per_dist_total.values())),
            'epoch': state.epoch,
            'step': state.global_step
        }

        print(metrics)
        for d in sorted(per_dist_total.keys()):
            acc_d = per_dist_correct[d] / per_dist_total[d]
            print(f"(N={per_dist_total[d]}) Seq-level accuracy for distance {d}: {acc_d}", flush=True)


training_args = GRPOConfig(
    output_dir=f"${REPO}/ckpts/grpo/{run_name}",
    num_train_epochs=args.num_train_epochs,
    per_device_train_batch_size=per_device_train_batch_size,
    per_device_eval_batch_size=128,
    eval_strategy="steps",
    save_strategy="steps",
    save_total_limit=1,
    load_best_model_at_end=False,
    run_name=run_name,
    disable_dropout=True,
    max_prompt_length=54,
    num_generations=8,
    seed=seed_value,
    max_completion_length=26,
    use_vllm=True,
    vllm_mode="colocate",
    loss_type=loss_type,
    logging_steps=500,
    learning_rate=learning_rate,
    weight_decay=0.01,
    beta=0.01,
)


trainer = GRPOTrainer(
    model=model,
    reward_funcs=reward_func_2,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    callbacks=[TestGenerationCallback()],
)

model.train()

# Resume logic — three cases in priority order:
#   1. Explicit --resume_from_checkpoint PATH supplied: honor it verbatim.
#      Used to bootstrap a 3-epoch run from a 1-epoch run's intermediate
#      checkpoint that lives in a DIFFERENT output_dir than ours.
#   2. output_dir already contains checkpoint-NNNN/ (from a prior timeout
#      in this very run): auto-resume from the latest one.
#   3. Neither: start training from scratch (model_name weights only).
output_dir = training_args.output_dir
explicit_resume = args.resume_from_checkpoint
has_partial_ckpt = os.path.isdir(output_dir) and any(
    d.startswith("checkpoint-") for d in os.listdir(output_dir)
)
if explicit_resume:
    print(f"Resuming GRPO from EXPLICIT checkpoint: {explicit_resume}", flush=True)
    trainer.train(resume_from_checkpoint=explicit_resume)
elif has_partial_ckpt:
    print(f"Resuming GRPO from auto-detected checkpoint in {output_dir}", flush=True)
    trainer.train(resume_from_checkpoint=True)
else:
    print(f"Starting GRPO from scratch (no prior checkpoint in {output_dir})", flush=True)
    trainer.train()

trainer.save_model(save_model_name)


model.eval()
with torch.no_grad():
    for example in dataset["test"]:
        input_ids = torch.tensor([example["input_ids"][:54]], device=model.device)
        attention_mask = torch.tensor(
            [example["attention_mask"][:54]], device=model.device
        )
        generated_ids = model.generate(
            input_ids, attention_mask=attention_mask, max_length=max_length
        ).to(model.device)
        generated_text = tokenizer.decode(
            generated_ids[0], skip_special_tokens=True
        )
        print("scramble:", example["scramble"])
        print("actual_solution:", example["solution"])
        print(
            "predicted_solution:", " ".join(generated_text.split()[54:])
        )
        print()
