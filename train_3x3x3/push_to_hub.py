"""
Convert 3x3x3 Figure 4 checkpoints to HuggingFace format.
9 model configs × 5 seeds = 45 models.
"""
import os
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from cubeLM.tokenizer import get_tokenizer

cube_size = "333"
n_heads = 16
n_layers = 16
n_dim = 1024
NUM_EPOCHS = 3
SEEDS = [100, 200, 300, 400, 500]

tokenizer, vocab = get_tokenizer(cube_size)
vocab_size = len(vocab)
max_length = 80

ckpts_dir = "${REPO}/ckpts"
hf_output_dir = "${DATA_ROOT}/hf_models/models_333/fig4"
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
    ckpt_path = os.path.join(ckpts_dir, ckpt_name)
    out_path = os.path.join(hf_output_dir, out_name)
    done_path = ckpt_path + ".done"

    if not os.path.exists(ckpt_path):
        print(f"SKIP (not found): {ckpt_path}")
        return False

    # Only convert ckpts whose training has fully converged (patience=10 fired and wrote .pt.done).
    # Mid-training best-loss saves left behind by TIMEOUT'd jobs would otherwise be silently
    # converted as if they were final models. Use launch_resume.sh to take them to convergence.
    if not os.path.exists(done_path):
        print(f"SKIP (not converged, no .done marker): {ckpt_name}")
        return False

    # Re-convert if the .pt is newer than the HF dir (i.e., training was resumed and improved
    # since last conversion). Compare ckpt mtime to a stable file inside the HF dir.
    if os.path.exists(out_path) and os.path.isdir(out_path):
        hf_marker = os.path.join(out_path, "config.json")
        if os.path.exists(hf_marker) and os.path.getmtime(hf_marker) >= os.path.getmtime(ckpt_path):
            print(f"SKIP (already converted, up-to-date): {out_path}")
            return True
        print(f"Re-converting (ckpt newer than HF dir): {ckpt_name} -> {out_name}")
    else:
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


for seed in SEEDS:
    # Pretrain-only (for probing)
    convert_checkpoint(
        f"pretrain_seed_{seed}_1024d_16L_16H.pt",
        f"pretrain_seed_{seed}")

    # SFT(D1) — best-loss checkpoint
    convert_checkpoint(
        f"sft_seed_{seed}_1024d_16L_16H_datatype_full_fig4_d1.pt",
        f"sft_seed_{seed}_fig4_d1")

    # SFT(D1∪D2)
    convert_checkpoint(
        f"sft_seed_{seed}_1024d_16L_16H_datatype_full_fig4_d1d2.pt",
        f"sft_seed_{seed}_fig4_d1d2")

    # PT+SFT(D1)
    convert_checkpoint(
        f"sft_seed_{seed}_1024d_16L_16H_datatype_full_pretrain_fig4_d1.pt",
        f"sft_seed_{seed}_pretrain_fig4_d1")

    # PT+SFT(D1∪D2)
    convert_checkpoint(
        f"sft_seed_{seed}_1024d_16L_16H_datatype_full_pretrain_fig4_d1d2.pt",
        f"sft_seed_{seed}_pretrain_fig4_d1d2")

    # Joint(D1)
    convert_checkpoint(
        f"joint_seed_{seed}_1024d_16L_16H_datatype_full_alpha_1.0_fig4_d1.pt",
        f"joint_seed_{seed}_fig4_d1")

    # Joint(D1∪D2)
    convert_checkpoint(
        f"joint_seed_{seed}_1024d_16L_16H_datatype_full_alpha_1.0_fig4_d1d2.pt",
        f"joint_seed_{seed}_fig4_d1d2")

# GRPO models
grpo_dir = os.path.join(ckpts_dir, "grpo")
if os.path.isdir(grpo_dir):
    for entry in os.listdir(grpo_dir):
        if "fig4" not in entry:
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
