"""
Inference + accuracy evaluation on the test set.
Loads an HF-format model, generates solutions for all test scrambles,
checks if each solution actually solves the cube, reports per-distance accuracy.

Supports both 2x2x2 and 3x3x3 via --cube_size flag.

Usage:
  python claude_inference.py --model_path /path/to/hf_model --cube_size 222
  python claude_inference.py --model_path /path/to/hf_model --cube_size 333 --test_data /path/to/test.csv

Output: prints per-distance accuracy and saves CSV to {model_name}_test_accuracy.csv
"""
import os
import argparse
import csv
from collections import defaultdict
from itertools import groupby
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GenerationConfig

from cubeLM.tokenizer import get_tokenizer
from cubeLM.CubeDataset import CubeDataset


def load_test_dataset(test_data_path, tokenizer, max_length, cube_size):
    """Load test CSV and build a CubeDataset, auto-handling non-split format.

    The WordLevel+Whitespace tokenizer needs face characters space-separated
    (`u u u u...`) and moves space-separated (`RR UU FF`). If the CSV is in
    the older non-split format (`uuuu...`, `RRRUUUFFF`), we insert spaces.
    Safe to apply to split-format input (no change).
    """
    num_squares = 54 if cube_size == "333" else 24
    with open(test_data_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty test data: {test_data_path}")

    needs_split = " " not in rows[0]["scramble"]
    if needs_split:
        print(f"Test data is non-split format; converting {len(rows)} rows to split format in memory.")
        for row in rows:
            scr = row["scramble"] or ""
            row["scramble"] = " ".join(scr)
            sol = row["solution"] or ""
            # Pack form `RRRUUUFFF` → groupby consecutive equal chars → `RRR UUU FFF`
            move_tokens = ["".join(g) for _, g in groupby(sol)]
            row["solution"] = " ".join(move_tokens)

    scrambles = [r["scramble"] for r in rows]
    solutions = [r["solution"] for r in rows]
    return CubeDataset(scrambles, solutions, tokenizer, max_length=max_length,
                       num_squares=num_squares, cube_size=cube_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to HF-format model directory")
    parser.add_argument("--cube_size", type=str, default="222", choices=["222", "333"])
    parser.add_argument("--test_data", type=str, default=None, help="Path to test CSV (auto-detected if not set)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for output CSV (default: same dir as model)")
    args = parser.parse_args()

    # Auto-detect test data path
    if args.test_data is None:
        if args.cube_size == "222":
            args.test_data = "${LEGACY_REPO}/data222_complete_faces_threshold_2_test_2starts_new.csv"
        else:
            args.test_data = "${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_test_3_150starts_leq11_split.csv"

    if not os.path.exists(args.test_data):
        raise FileNotFoundError(f"Test data not found: {args.test_data}")

    # Setup
    if args.cube_size == "222":
        from pytwisty_moves import apply_moves
        solved_state = "uuuurrrrffffddddllllbbbb"
        n_faces = 24
        max_length = 50
        max_new_tokens = 20
    else:
        from moves_333 import apply_moves
        solved_state = "uuuuuuuuurrrrrrrrrfffffffffdddddddddlllllllllbbbbbbbbb"
        n_faces = 54
        max_length = 80
        max_new_tokens = 20

    tokenizer, vocab = get_tokenizer(args.cube_size)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    # Load model
    print(f"Loading model: {args.model_path}")
    model = GPT2LMHeadModel.from_pretrained(args.model_path, trust_remote_code=True)
    model.to(device)
    model.eval()

    # Load test data
    print(f"Loading test data: {args.test_data}")
    dataset = load_test_dataset(args.test_data, tokenizer, max_length, args.cube_size)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    generation_config = GenerationConfig(do_sample=False)

    # Run inference
    per_dist_correct = defaultdict(int)
    per_dist_total = defaultdict(int)
    total_correct = 0
    total_count = 0
    raw_predictions = []

    print(f"Running inference on {len(dataset)} test examples...")
    with torch.no_grad():
        for input_ids, attention_mask, cube_states, scrambles in tqdm(dataloader):
            input_ids_prompt = input_ids[:, :n_faces].to(device)
            attention_mask_prompt = attention_mask[:, :n_faces].to(device)

            generated_ids = model.generate(
                input_ids_prompt,
                attention_mask=attention_mask_prompt,
                max_new_tokens=max_new_tokens,
                generation_config=generation_config,
            )

            generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            for idx, text in enumerate(generated_text):
                scramble_str = scrambles[idx].replace(" ", "")
                tokens = text.split()
                solution_tokens = tokens[n_faces:]

                # Get gold solution length for distance
                gold_solution = tokenizer.decode(input_ids[idx][n_faces:], skip_special_tokens=True).split()
                gold_dist = sum(1 for tok in gold_solution if tok and tok[0].isupper())

                # Check if predicted solution solves the cube within N+3 moves
                # (matches workshop paper definition: solve within optimal + 3)
                move_tokens = [t for t in solution_tokens if t and t[0].isupper()]
                try:
                    final_state = apply_moves(scramble_str, move_tokens)
                    is_correct = int(final_state == solved_state and len(move_tokens) <= gold_dist + 3)
                except (AssertionError, ValueError):
                    is_correct = 0

                per_dist_correct[gold_dist] += is_correct
                per_dist_total[gold_dist] += 1
                total_correct += is_correct
                total_count += 1
                raw_predictions.append((
                    scramble_str,
                    gold_dist,
                    " ".join(gold_solution),
                    " ".join(solution_tokens),
                    is_correct,
                ))

    # Print results
    model_name = os.path.basename(args.model_path.rstrip("/"))
    overall_acc = total_correct / total_count if total_count > 0 else 0
    print(f"\n=== Results for {model_name} ===")
    print(f"Overall accuracy: {overall_acc:.4f} ({total_correct}/{total_count})")
    print()
    for d in sorted(per_dist_total.keys()):
        acc = per_dist_correct[d] / per_dist_total[d]
        print(f"(N={per_dist_total[d]}) Seq-level accuracy for distance {d}: {acc:.4f}")

    # Save CSV
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        csv_path = os.path.join(args.output_dir, f"{model_name}_test_accuracy.csv")
    else:
        csv_path = os.path.join(os.path.dirname(args.model_path.rstrip("/")), f"{model_name}_test_accuracy.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["distance", "correct", "total", "accuracy"])
        for d in sorted(per_dist_total.keys()):
            writer.writerow([d, per_dist_correct[d], per_dist_total[d],
                             per_dist_correct[d] / per_dist_total[d]])
        writer.writerow(["overall", total_correct, total_count, overall_acc])
    print(f"\nSaved: {csv_path}")

    # Save raw predictions for offline re-scoring
    raw_path = csv_path.replace("_test_accuracy.csv", "_test_predictions.csv")
    with open(raw_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scramble", "gold_distance", "gold_solution", "predicted", "is_correct"])
        writer.writerows(raw_predictions)
    print(f"Saved: {raw_path}")


if __name__ == "__main__":
    main()
