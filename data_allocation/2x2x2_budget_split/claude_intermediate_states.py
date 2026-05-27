"""
2x2x2 sweep probing — linear probes on all 8 layers, hardcoded for 2x2x2 sweep.

Mirrors ${LEGACY_REPO}/final_probes/intermediate_states.py with the workshop
paper's 2x2x2 configuration (all 8 layers, 2x2x2 data paths, sweep output dirs).

Uses the workshop paper's probe setup:
- random_seq_on_train = True   (probes train on random-move sequences)
- random_seq_on_eval  = False  (probes evaluated on optimal-solution sequences)
- lr = 1e-3, wd = 0.01, batch_size = 32, valid_patience = 10, num_epochs = 1
- Train data:      data222_complete_faces_threshold_2_train_2starts_new.csv
- Test  data:      data222_complete_faces_threshold_2_test_2starts_new.csv

Usage (called by launch_probes.sh for each HF model):
    python3 claude_222_sweep/claude_intermediate_states.py --model_path <HF model dir>
"""
import os
import sys
import json
import argparse

# Reuse the main() function from the canonical probing script without modifying it.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from intermediate_states import main  # noqa: E402


cube_size = "222"
vocab_222 = {
    "r": 0, "u": 1, "f": 2, "l": 3, "d": 4, "b": 5,
    "R": 6, "RR": 7, "RRR": 8,
    "U": 9, "UU": 10, "UUU": 11,
    "F": 12, "FF": 13, "FFF": 14,
    "<|endoftext|>": 15,
}
max_moves = 11
max_length = 50

TRAIN_DATA = "${DATA_ROOT}/gpt2/data222_complete_faces_threshold_2_train_2starts_new.csv"
TEST_DATA = "${LEGACY_REPO}/data222_complete_faces_threshold_2_test_2starts_new.csv"

OUTPUT_PROBES_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_222_bell2"
OUTPUT_RESULTS_DIR = "${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_222_bell2"


def get_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    # Inject the 2x2x2 globals into the imported intermediate_states module,
    # since `main()` references them as module-level globals.
    import intermediate_states as _is
    from pytwisty_moves import apply_moves as _apply_moves_222
    _is.cube_size = cube_size
    _is.APPLY_MOVES = _apply_moves_222
    _is.vocab = vocab_222
    _is.vocab_size = len(vocab_222)
    _is.max_length = max_length
    _is.possible_moves = ["R", "RR", "RRR", "U", "UU", "UUU", "F", "FF", "FFF"]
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
            "record_module_names": [
                "transformer.h.0",
                "transformer.h.1",
                "transformer.h.2",
                "transformer.h.3",
                "transformer.h.4",
                "transformer.h.5",
                "transformer.h.6",
                "transformer.h.7",
            ],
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
