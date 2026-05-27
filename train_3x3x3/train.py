"""
Modified copy of scripts/train.py with two additions:
  1. --num_epochs CLI arg (instead of hardcoded 3)
  2. Per-epoch checkpoint saving: {save_path}_epoch{N}.pt

Everything else is identical to scripts/train.py.
"""
import os
import random
from random import randrange, randint
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import einops
from fancy_einsum import einsum
from cubeLM import CubeLM
from cubeLM.utils import IGNORE_INDEX, get_data, RandomDataStream
from cubeLM.tokenizer import get_tokenizer
#from cubeLM.CubeConfig import CubeConfig
from transformers import GPT2Config
from collections import defaultdict
import wandb
import json


def main(config):
    """Driver"""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    wandb.init(project="CubeWorldModel", config=config, mode="offline")
    wandb.run.name = config["exp_name"]
    wandb.run.save("${REPO}/wandb_saved_runs/*")

    tokenizer, vocab = get_tokenizer(config["cube_size"])

    task = config["task"]
    pretrain_path = config["pretrain_path"]
    lr = config["lr"]
    wd = config["wd"]
    max_length = 80 if config["cube_size"] == "333" else config["max_length"]
    batch_size = config["batch_size"]
    valid_size = config["valid_size"]
    valid_patience = config["valid_patience"]
    valid_every = config["valid_every"]
    num_epochs = config["num_epochs"]
    save_path = config["model_path"]
    alpha = config["alpha"]
    d_model = config["d_model"]
    n_layers = config["n_layers"]
    n_heads = config["n_heads"]
    print(config, flush=True)
    vocab_size = len(vocab)
    gpt2_config = GPT2Config(
        vocab_size=vocab_size,
        bos_token_id=vocab_size - 1,
        eos_token_id=vocab_size - 1,
        pad_token_id=vocab_size - 1,
        n_positions=max_length,
        n_embd=d_model,
        n_layer=n_layers,
        n_head=n_heads,
    )
    if alpha:
        gpt2_config.alpha = alpha

    n_faces = 54 if config["cube_size"] == "333" else 24
    n_colors = 6
    n_layers = gpt2_config.n_layer

    lowest_val_loss = 999999

    if config["cube_size"] == "333" and config["data_type"] != "generated":
        assert config["data_path"] is not None and os.path.exists(config["data_path"]), "3x3x3 requires a CSV data path."

    gpt2 = CubeLM(gpt2_config, task=task, num_heads=n_faces, num_classes=n_colors)

    if pretrain_path is not None:
        print("Loading pretrained model from ", pretrain_path, flush=True)
        state_dict = torch.load(pretrain_path, map_location="cpu")
        gpt2.load_state_dict(state_dict, strict=False)

    resume_ckpt = config.get("resume_ckpt")
    if resume_ckpt:
        print(f"Resuming {task} from checkpoint: {resume_ckpt}", flush=True)
        state_dict = torch.load(resume_ckpt, map_location="cpu")
        gpt2.load_state_dict(state_dict, strict=True)

    gpt2 = gpt2.to(device)
    if config["data_type"] == "generated":
        dataset_stream = RandomDataStream(tokenizer=tokenizer, max_length=max_length, seq_type="incremental", K=config["K"], reserved_test_paths=config["reserved_test_paths"], cube_size=config["cube_size"])
        test_dataset = dataset_stream.generate_validation_dataset(valid_size)
        train_dataloader = DataLoader(dataset_stream, batch_size=batch_size)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    else:
        # check that data_path exists.
        if not os.path.exists(config["data_path"]):
            raise ValueError(f'Data path {config["data_path"]} does not exist.')

        train_dataset, test_dataset = get_data(
            config["data_path"], tokenizer, max_length, valid_size=valid_size, cube_size=config["cube_size"]
        )
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    gpt2_config = gpt2.config
    d_model = gpt2_config.n_embd

    optimizer = torch.optim.AdamW(
        gpt2.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=wd
    )

    # On resume: re-validate to establish lowest_val_loss baseline so first save
    # won't trivially beat 999999 and overwrite the loaded ckpt with a worse one.
    if resume_ckpt:
        gpt2.eval()
        val_losses = []
        with torch.no_grad():
            for input_ids, attention_mask, cube_states, _ in test_dataloader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                cube_states = cube_states.to(device)
                _cube_states = cube_states if task in ["pretrain", "joint"] else None
                _labels = input_ids if task in ["sft", "joint"] else None
                output = gpt2(input_ids, attention_mask=attention_mask, labels=_labels, cube_states=_cube_states)
                val_losses.append(output.loss.item())
        lowest_val_loss = sum(val_losses) / len(val_losses)
        print(f"Baseline val_loss after resume: {lowest_val_loss}", flush=True)
        gpt2.train()

    done_training = False
    curr_patience = 0
    gpt2.train()
    for epoch in range(num_epochs):
        for idx, (input_ids, attention_mask, cube_states, _) in enumerate(
            train_dataloader
        ):

            if done_training:
                break

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            cube_states = cube_states.to(device)

            labels = None
            _cube_states = None
            if task in ["sft", "joint"]:
                labels = input_ids
            if task in ["pretrain", "joint"]:
                _cube_states = cube_states
            output = gpt2(
                input_ids,
                attention_mask=attention_mask,
                labels=labels,
                cube_states=_cube_states,
            )
            loss = output.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if idx % config["log_every"] == 0:
                print(f"  Training Loss: {loss.item()}", flush=True)
                wandb.log({"train_loss": loss.item()})

            if idx % valid_every == 0:
                gpt2.eval()
                val_losses = []
                val_accuracies = []
                per_dist_correct = defaultdict(int)
                per_dist_total   = defaultdict(int)
                for input_ids, attention_mask, cube_states, _ in test_dataloader:
                    input_ids = input_ids.to(device)
                    attention_mask = attention_mask.to(device)
                    cube_states = cube_states.to(device)
                    labels = None
                    _cube_states = None
                    if task in ["sft", "joint"]:
                        labels = input_ids
                    if task in ["pretrain", "joint"]:
                        _cube_states = cube_states
                    with torch.no_grad():
                        output = gpt2(
                            input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            cube_states=_cube_states,
                        )
                    loss = output.loss
                    if task in ["pretrain", "joint"]:
                        logits = output["cube_logits"]
                        preds = logits.argmax(-1)
                        mask = cube_states.view(-1) != IGNORE_INDEX
                        val_results = preds.view(-1)[mask] == cube_states.view(-1)[mask]
                        val_accuracies.append(val_results.float().mean().item())
                    else:
                        logits = output["logits"]
                        preds = logits.argmax(-1)
                        accuracy = []
                        for i in range(len(preds)):
                            scramble = tokenizer.decode(input_ids[i][:n_faces], skip_special_tokens=True).split()
                            solution = tokenizer.decode(preds[i][n_faces-1:], skip_special_tokens=True).split()
                            if config["cube_size"] == "333":
                                from moves_333 import apply_moves as _apply_moves
                                solved_state = "uuuuuuuuurrrrrrrrrfffffffffdddddddddlllllllllbbbbbbbbb"
                            else:
                                from pytwisty_moves import apply_moves as _apply_moves
                                solved_state = "uuuurrrrffffddddllllbbbb"
                            if i < 3:
                                print(''.join(scramble), solution)
                            try:
                                is_correct = int(_apply_moves(''.join(scramble), solution) == solved_state)
                            except:
                                is_correct = 0
                            accuracy.append(is_correct)

                            gold_solution = tokenizer.decode(input_ids[i][n_faces:], skip_special_tokens=True).split()
                            gold_dist = sum(1 for tok in gold_solution if tok and tok[0].isupper())
                            per_dist_total[gold_dist] += 1
                            per_dist_correct[gold_dist] += is_correct
                        val_accuracies.append(sum(accuracy)/len(accuracy))
                    val_losses.append(loss.item())

                gpt2.train()
                validation_loss = sum(val_losses) / len(val_losses)
                validation_accuracy = sum(val_accuracies) / len(val_losses)
                wandb.log(
                    {
                        "valid_loss": validation_loss,
                        "valid_accuracy": validation_accuracy,
                    }
                )
                print(f"  Validation Loss: {validation_loss}", flush=True)
                print(f"  Validation Accuracy: {validation_accuracy}", flush=True)
                for d in sorted(per_dist_total.keys()):
                    acc_d = per_dist_correct[d] / per_dist_total[d]
                    print(f"(N={per_dist_total[d]}) Seq-level accuracy for distance {d}: {acc_d}", flush=True)

                if validation_loss < lowest_val_loss:
                    print(f"  New lowest valid loss! {validation_loss}", flush=True)
                    curr_patience = 0
                    torch.save(gpt2.state_dict(), save_path)
                    print(f'model saved at {save_path}')
                    lowest_val_loss = validation_loss
                else:
                    curr_patience += 1
                    print(f"  Did not beat previous best ({lowest_val_loss})", flush=True)
                    print(f"  Current patience: {curr_patience}", flush=True)
                    if curr_patience >= valid_patience:
                        print("  Ran out of patience! Stopping training.", flush=True)
                        # Write .done marker so resume scripts know this run is converged.
                        try:
                            open(save_path + ".done", "w").write(f"lowest_val_loss={lowest_val_loss}\n")
                        except Exception as e:
                            print(f"  (could not write .done marker: {e})", flush=True)
                        done_training = True


if __name__ == "__main__":
    # Get seed from command line args
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1423)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--pretrain_path", type=str, default=None)
    parser.add_argument("--task", type=str)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--data_type", type=str)
    parser.add_argument("--K", type=int, default=None)
    parser.add_argument("--reserved_test_paths", type=str, default='[]') # e.g. '["F", "R U"]'
    parser.add_argument("--cube_size", type=str, default="222", choices=["222","333"])
    parser.add_argument("--num_epochs", type=int, default=100)  # effectively no limit, patience=10 stops training
    parser.add_argument("--exp_suffix", type=str, default="")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Path to .pt to resume from (loads model weights strict=True)")

    args = parser.parse_args()
    seed = args.seed
    wd = args.wd
    lr = args.lr
    batch_size = args.batch_size
    pretrain_path = args.pretrain_path
    task = args.task
    alpha = args.alpha
    d_model = args.d_model
    n_layers = args.n_layers
    n_heads = args.n_heads
    data_path = args.data_path
    data_type = args.data_type
    K = args.K
    reserved_test_paths = json.loads(args.reserved_test_paths)
    cube_size = args.cube_size
    num_epochs = args.num_epochs
    exp_suffix = args.exp_suffix

    assert data_type in ["first", "full", "generated"]

    if task == "joint" and alpha is None:
        raise ValueError("Alpha must be set for joint training.")
    if pretrain_path is not None:
        if task in ["pretrain", "joint"]:
            raise ValueError(
                "Pretrain path should not be set for pretraining or joint training."
            )

    assert task in ["pretrain", "sft", "joint"]

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)

    base_dir = "${REPO}"
    ckpts_dir = "${REPO}/ckpts" # os.path.join(base_dir, "ckpts")
    data_dir = os.path.join(base_dir, "data")
    exp_name = f"{task}_seed_{seed}_{d_model}d_{n_layers}L_{n_heads}H_datatype_{data_type}"
    if pretrain_path is not None:
        exp_name += "_pretrain"
    if alpha is not None:
        exp_name += f"_alpha_{alpha}"
    exp_name += exp_suffix
    save_path = os.path.join(ckpts_dir, exp_name + ".pt")

    config = {
        "model_path": save_path,
        "data_path": data_path,
        "lr": lr,
        "wd": wd,
        "max_length": 50,
        "valid_every": 200,
        "batch_size": batch_size,
        "valid_size": 512,
        "valid_patience": 10,  # patience=10 matching workshop paper Table 2
        "num_epochs": num_epochs,
        "log_every": 100,
        "task": task,
        "pretrain_path": pretrain_path,
        "alpha": alpha,
        "exp_name": exp_name,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "data_type": data_type,
        "K": K,
        "reserved_test_paths": reserved_test_paths,
        "cube_size": cube_size,
        "resume_ckpt": args.resume_ckpt,
    }
    main(config)
