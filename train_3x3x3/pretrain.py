"""
Modified copy of scripts/pretrain.py with one addition:
  1. --num_epochs CLI arg (instead of hardcoded 3)

Everything else is identical to scripts/pretrain.py.
"""
import os
import random
from random import randrange, randint
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import einops
from fancy_einsum import einsum
from cubeLM import CubeLM
from cubeLM.utils import IGNORE_INDEX, get_pretrain_data
from cubeLM.tokenizer import get_tokenizer
#from cubeLM.CubeConfig import CubeConfig
from transformers import GPT2Config
from collections import defaultdict
import wandb


def main(config):
    """Driver"""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    wandb.init(project="CubeWorldModel_Pretrain", config=config, mode="offline")
    wandb.run.name = config["exp_name"]
    wandb.run.save("${REPO}/wandb_saved_runs/*")

    tokenizer, vocab = get_tokenizer(config["cube_size"])

    lr = config["lr"]
    wd = config["wd"]
    max_length = 80 if config["cube_size"] == "333" else config["max_length"]
    batch_size = config["batch_size"]
    valid_size = config["valid_size"]
    valid_patience = config["valid_patience"]
    valid_every = config["valid_every"]
    num_epochs = config["num_epochs"]
    save_path = config["model_path"]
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

    n_faces = 54 if config["cube_size"] == "333" else 24
    n_colors = 6
    n_layers = gpt2_config.n_layer

    lowest_val_loss = 999999

    gpt2 = CubeLM(gpt2_config, task="pretrain", num_heads=n_faces, num_classes=n_colors)

    resume_ckpt = config.get("resume_ckpt")
    if resume_ckpt:
        print(f"Resuming pretrain from checkpoint: {resume_ckpt}", flush=True)
        state_dict = torch.load(resume_ckpt, map_location="cpu")
        gpt2.load_state_dict(state_dict, strict=True)

    gpt2 = gpt2.to(device)
    train_dataset, test_dataset = get_pretrain_data(
        config["data_path"], tokenizer, max_length, valid_size=valid_size, cube_size=config["cube_size"]
    )
    # train_dataset = Subset(train_dataset, range(min(3_000_000, len(train_dataset))))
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
                output = gpt2(input_ids, attention_mask=attention_mask, labels=None, cube_states=cube_states)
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
                per_step_correct = defaultdict(int)
                per_step_total   = defaultdict(int)
                for input_ids, attention_mask, cube_states, _ in test_dataloader:
                    input_ids = input_ids.to(device)
                    attention_mask = attention_mask.to(device)
                    cube_states = cube_states.to(device)
                    labels = None
                    _cube_states = cube_states
                    with torch.no_grad():
                        output = gpt2(
                            input_ids,
                            attention_mask=attention_mask,
                            labels=labels,
                            cube_states=_cube_states,
                        )
                    loss = output.loss
                    logits = output["cube_logits"]
                    preds = logits.argmax(-1)
                    mask = cube_states.view(-1) != IGNORE_INDEX
                    val_results = preds.view(-1)[mask] == cube_states.view(-1)[mask]
                    val_accuracies.append(val_results.float().mean().item())
                    val_losses.append(loss.item())

                    B = cube_states.size(0)
                    for b in range(B):
                        valid_idx = (cube_states[b, :, 0] != IGNORE_INDEX).nonzero(as_tuple=False).squeeze(-1)
                        if valid_idx.numel() == 0:
                            continue
                        L_states = int(valid_idx.numel())
                        L_moves  = max(L_states - 1, 0)
                        for n in range(1, L_moves + 1):
                            t_idx  = valid_idx[n]
                            mask_t = (cube_states[b, t_idx] != IGNORE_INDEX)
                            per_step_total[n]   += mask_t.sum().item()
                            per_step_correct[n] += ((preds[b, t_idx] == cube_states[b, t_idx]) & mask_t).sum().item()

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
                for n in sorted(per_step_total.keys()):
                    acc_n = per_step_correct[n] / max(per_step_total[n], 1)
                    print(f"    Accuracy after {n} moves (per-facelet): {acc_n}")
                if validation_loss < lowest_val_loss:
                    print(f"  New lowest valid loss! {validation_loss}", flush=True)
                    curr_patience = 0
                    torch.save(gpt2.state_dict(), save_path)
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
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=8)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--data_path", type=str)
    parser.add_argument("--cube_size", type=str, default="222", choices=["222","333"])
    parser.add_argument("--num_epochs", type=int, default=100)  # effectively no limit, patience=10 stops training
    parser.add_argument("--exp_suffix", type=str, default="")
    parser.add_argument("--resume_ckpt", type=str, default=None, help="Path to .pt to resume from (loads model weights strict=True)")

    args = parser.parse_args()
    seed = args.seed
    wd = args.wd
    lr = args.lr
    batch_size = args.batch_size
    d_model = args.d_model
    n_layers = args.n_layers
    n_heads = args.n_heads
    data_path = args.data_path
    cube_size = args.cube_size
    num_epochs = args.num_epochs
    exp_suffix = args.exp_suffix

    # check that data_path exists.
    if not os.path.exists(data_path):
        raise ValueError(f"Data path {data_path} does not exist.")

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
    exp_name = f"pretrain_seed_{seed}_{d_model}d_{n_layers}L_{n_heads}H{exp_suffix}"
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
        "exp_name": exp_name,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "cube_size": cube_size,
        "resume_ckpt": args.resume_ckpt,
    }
    main(config)
