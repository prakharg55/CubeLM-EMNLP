"""
Convert 2x2x2 sweep checkpoints (.pt state dicts) to HuggingFace format.
Adapted from scripts/push_to_hub.py for the 2x2x2 <cluster> sweep models.

Saves locally (for probing) rather than pushing to HuggingFace Hub.
"""
import os
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from cubeLM.tokenizer import get_tokenizer

cube_size = "222"
n_heads = 8
n_layers = 8
n_dim = 512
SEED = 42
NUM_EPOCHS = 5

tokenizer, vocab = get_tokenizer(cube_size)
vocab_size = len(vocab)
max_length = 50

ckpts_dir = "${DATA_ROOT}/cubeLM/ckpts"
hf_output_dir = "${DATA_ROOT}/gpt2/final_probes/<user>_models/models_222/models_v2"
os.makedirs(hf_output_dir, exist_ok=True)

gpt2_config = GPT2Config(
    vocab_size=vocab_size,
    bos_token_id=vocab_size - 1,
    eos_token_id=vocab_size - 1,
    pad_token_id=vocab_size - 1,
    n_positions=max_length,
    n_embd=n_dim,
    n_layer=n_layers,
    n_head=n_heads,
)


def convert_checkpoint(ckpt_name, out_name):
    """Convert a single .pt checkpoint to HF format."""
    ckpt_path = os.path.join(ckpts_dir, ckpt_name)
    out_path = os.path.join(hf_output_dir, out_name)

    if not os.path.exists(ckpt_path):
        print(f"SKIP (not found): {ckpt_path}")
        return False

    if os.path.exists(out_path) and os.path.isdir(out_path):
        print(f"SKIP (already converted): {out_path}")
        return True

    print(f"Converting: {ckpt_name} -> {out_name}")

    model = GPT2LMHeadModel(config=gpt2_config)
    model.resize_token_embeddings(len(vocab))

    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict, strict=False)

    model.config.architectures = ["GPT2LMHeadModel"]
    model.eval()

    tokenizer.save_pretrained(out_path)
    model.save_pretrained(out_path)
    print(f"  Saved to: {out_path}")
    return True


# === Pretrain per-epoch checkpoints ===
# 1/8 through 7/8
for k_num in range(1, 8):
    for ep in range(1, NUM_EPOCHS + 1):
        convert_checkpoint(
            f"pretrain_seed_{SEED}_512d_8L_8H_r{k_num}of8_epoch{ep}.pt",
            f"pretrain_r{k_num}of8_epoch{ep}")
# 8/8: pretrain-only (full D1)
for ep in range(1, NUM_EPOCHS + 1):
    convert_checkpoint(
        f"pretrain_seed_{SEED}_512d_8L_8H_r8of8_epoch{ep}.pt",
        f"pretrain_r8of8_epoch{ep}")

# === SFT checkpoints ===
# 0/8: SFT-only
for ep in range(1, NUM_EPOCHS + 1):
    convert_checkpoint(
        f"sft_seed_{SEED}_512d_8L_8H_datatype_full_r0of8_epoch{ep}.pt",
        f"sft_r0of8_epoch{ep}")

# 1/8 through 7/8: pretrain+SFT
for k_num in range(1, 8):
    for ep in range(1, NUM_EPOCHS + 1):
        convert_checkpoint(
            f"sft_seed_{SEED}_512d_8L_8H_datatype_full_pretrain_r{k_num}of8_epoch{ep}.pt",
            f"sft_r{k_num}of8_epoch{ep}")

# === GRPO models (already in HF format from TRL) ===
# Only pick up sweep models (contain "r*of8" but NOT "fxsft" or "fig4")
grpo_dir = os.path.join(ckpts_dir, "grpo")
if os.path.isdir(grpo_dir):
    for entry in os.listdir(grpo_dir):
        # Filter: must contain "of8", must NOT contain "fxsft" or "fig4" or "seed_"
        if "of8" not in entry or "fxsft" in entry or "fig4" in entry or "seed_" in entry:
            continue
        full_path = os.path.join(grpo_dir, entry)
        if not os.path.isdir(full_path):
            continue
        if not os.path.exists(os.path.join(full_path, "config.json")):
            checkpoints = sorted([d for d in os.listdir(full_path) if d.startswith("checkpoint-")])
            if checkpoints:
                full_path = os.path.join(full_path, checkpoints[-1])
                if not os.path.exists(os.path.join(full_path, "config.json")):
                    continue
            else:
                continue

        out_name = f"grpo_{entry}"
        out_path = os.path.join(hf_output_dir, out_name)

        if os.path.exists(out_path):
            print(f"SKIP (already converted): {out_path}")
            continue

        print(f"Copying GRPO model: {entry} -> {out_name}")
        model = GPT2LMHeadModel.from_pretrained(full_path)
        model.config.architectures = ["GPT2LMHeadModel"]
        model.eval()
        tokenizer.save_pretrained(out_path)
        model.save_pretrained(out_path)
        print(f"  Saved to: {out_path}")

print("\nDone!")
