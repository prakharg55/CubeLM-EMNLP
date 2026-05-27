import os
import time
import torch

# from transformers import GPT2Config
# from cubeLM.CubeConfig import CubeConfig
# from cubeLM.tokenizer import vocab, hf_tokenizer as tokenizer
# from cubeLM import CubeLM
from transformers import AutoModelForCausalLM


def load_ckpt(ckpt_dir):
    dirs = os.listdir(ckpt_dir)
    ckpt_num = max(
        [int(d.replace("checkpoint-", "")) for d in dirs if d.startswith("checkpoint-")]
    )
    ckpt_dir = os.path.join(ckpt_dir, f"checkpoint-{ckpt_num}")
    print(f"Loading checkpoint from {ckpt_dir}")
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir)
    return model


base_dir = "${REPO}"
for _type in ["sft", "pretrain", "joint"]:
    for seed in [100, 200, 300, 400, 500]:
        if _type == "sft":
            ckpt_name = f"grpo_sft_seed_{seed}_512d_8L_8H_batchsize_256_lr_1e-05"
            save_name = f"grpo_sft_seed_{seed}"
        elif _type == "pretrain":
            ckpt_name = f"grpo_sft_seed_{seed}_512d_8L_8H_datatype_first_pretrain_batchsize_256_lr_1e-05"
            save_name = f"grpo_sft_seed_{seed}_with_pretrain"
        elif _type == "joint":
            ckpt_name = (
                f"grpo_joint_seed_{seed}_512d_8L_8H_alpha_1.0_batchsize_256_lr_1e-05"
            )
            save_name = f"grpo_joint_seed_{seed}"

        # tokenizer.push_to_hub(f"ajyl/{ckpt_name}")
        ckpt_path = os.path.join(base_dir, f"ckpts/grpo/{ckpt_name}")
        model = load_ckpt(ckpt_path)
        model.eval()

        # gpt2_config.register_for_auto_class()
        #model.register_for_auto_class("AutoModelForCausalLM")
        #model.config.architectures = ["GPT2LMHeadModel"]
        #model.config.auto_map = {"AutoModelForCausalLM": "GPT2LMHeadModel"}
        #model.eval()
        model.push_to_hub(f"ajyl/{save_name}")
        # sleep for 3 seconds
        time.sleep(3)
