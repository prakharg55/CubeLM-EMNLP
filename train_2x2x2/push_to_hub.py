import os
import torch
from transformers import GPT2Config, GPT2LMHeadModel
#from cubeLM.CubeConfig import CubeConfig
from cubeLM.tokenizer import get_tokenizer
from cubeLM import CubeLM

cube_size = "333"  # set "222" or "333" as needed

base_dir = "${DATA_ROOT}/cubeLM"
for seed in [100]: # [100, 200, 300, 400, 500]
    ckpt_name = "pretrain_seed_10002_1024d_16L_16H.pt" # "sft_seed_75252_1024d_16L_16H_datatype_full_pretrain.pt" # "sft_seed_1002_1024d_16L_16H_datatype_full.pt" # "grpo_sft_seed_2416161_1024d_16L_16H_datatype_generated_pretrain_batchsize_128_lr_1e-05" # f"sft_seed_{seed}_512d_8L_8H_datatype_first_pretrain"
    n_heads = 16
    n_layers = 16
    n_dim = 1024
    
    tokenizer, vocab = get_tokenizer(cube_size)
    
    ckpt_path = os.path.join(base_dir, f"ckpts/{ckpt_name}") # f"ckpts/{ckpt_name}.pt"
    vocab_size = len(vocab)
    max_length = 80 if cube_size == "333" else 50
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
    # model = CubeLM(gpt2_config, task="sft", num_heads=n_heads, num_classes=6)
    model = GPT2LMHeadModel(config=gpt2_config)
    model.resize_token_embeddings(len(vocab))
    
    if os.path.isdir(ckpt_path):
        model = GPT2LMHeadModel.from_pretrained(ckpt_path)
    else:
        state_dict = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
    
    #gpt2_config.register_for_auto_class()
    # model.register_for_auto_class("AutoModelForCausalLM")
    model.config.architectures = ["GPT2LMHeadModel"]
    # model.config.auto_map = {
        # "AutoModelForCausalLM": "GPT2LMHeadModel"
    # }
    model.eval()
    tokenizer.push_to_hub(f"<user>/{ckpt_name}")
    model.push_to_hub(f"<user>/{ckpt_name}")
    # tokenizer.save_pretrained(f"${DATA_ROOT}/cubeLM/ckpts/for_grpo/{ckpt_name}")
    # model.save_pretrained(f"${DATA_ROOT}/cubeLM/ckpts/for_grpo/{ckpt_name}")
