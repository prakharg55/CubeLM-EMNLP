"""
3x3x3 sweep probing — linear probes on all 16 layers with workshop-paper config,
hardcoded for the claude_333_sweep/ pipeline (leq11 data, 1024d/16L/16H models).

Mirrors claude_222_sweep/claude_intermediate_states.py exactly except for:
- 333-specific hyperparameters (vocab_333, n_faces=54, max_length=80, max_moves=11)
- 16 layers (h.0..h.15) instead of 8
- <cluster> cluster paths (${LEGACY_REPO}/final_probes, ${DATA_ROOT}/...)
- leq11 train/test data (matching what these models were trained on)
- Output dirs scoped to .._333_leq11_sweep
"""
import os
import sys
import json
import argparse

# Reuse the canonical probing script's main() without modifying it.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from intermediate_states import main  # noqa: E402


cube_size = "333"
vocab_333 = {
    "r": 0, "u": 1, "f": 2, "l": 3, "d": 4, "b": 5,
    "R": 6, "RR": 7, "RRR": 8,
    "U": 9, "UU": 10, "UUU": 11,
    "F": 12, "FF": 13, "FFF": 14,
    "L": 15, "LL": 16, "LLL": 17,
    "D": 18, "DD": 19, "DDD": 20,
    "B": 21, "BB": 22, "BBB": 23,
    "<|endoftext|>": 24,
}
max_moves = 11   # leq11 data caps at 11 moves
max_length = 80

TRAIN_DATA = "${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11.csv"
TEST_DATA  = "${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_test_3_150starts_uniform_leq11.csv"

OUTPUT_PROBES_DIR  = "${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_333_leq11_sweep"
OUTPUT_RESULTS_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_leq11_sweep"


def get_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    import intermediate_states as _is
    from moves_333 import apply_moves as _apply_moves_333

    _is.cube_size = cube_size
    _is.APPLY_MOVES = _apply_moves_333
    _is.vocab = vocab_333
    _is.vocab_size = len(vocab_333)
    _is.max_length = max_length
    _is.possible_moves = [
        "R", "RR", "RRR", "U", "UU", "UUU", "F", "FF", "FFF",
        "L", "LL", "LLL", "D", "DD", "DDD", "B", "BB", "BBB",
    ]
    _is.max_moves = max_moves

    os.makedirs(OUTPUT_PROBES_DIR, exist_ok=True)
    os.makedirs(OUTPUT_RESULTS_DIR, exist_ok=True)

    args = get_cli_args()
    data = dict()
    for timestep in range(max_moves + 1):
        config = {
            "model_path": args.model_path,
            "train_data_path": TRAIN_DATA,
            "test_data_path": TEST_DATA,
            "lr": 1e-3,
            "wd": 0.01,
            "valid_every": 200,
            "batch_size": 32,
            "valid_size": 512,
            "test_size": 1024,
            "valid_patience": 10,
            "record_module_names": [f"transformer.h.{i}" for i in range(16)],
            "num_epochs": 1,
            "timestep": timestep,
            "random_seq_on_eval": False,
            "random_seq_on_train": True,
            "output_dir": OUTPUT_PROBES_DIR,
        }
        data[timestep] = main(config)

    model_name = config["model_path"].rstrip("/").split("/")[-1]
    outfile_name = os.path.join(OUTPUT_RESULTS_DIR, f"{model_name}.json")
    with open(outfile_name, "w") as outfile:
        outfile.write(json.dumps(data, indent=4))
    print(f"Saved: {outfile_name}")
