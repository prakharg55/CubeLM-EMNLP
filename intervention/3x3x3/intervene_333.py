"""
3x3x3 intervention experiment — analog of ${LEGACY_REPO}/final_probes/intervene.py.

Reuses ${LEGACY_REPO}/final_probes/intervene_utils.py without changes — that
file's hook math is cube-size-agnostic.

Adaptations from the 222 original:
- vocab_333 (25 tokens) instead of vocab_222 (16)
- 18 candidate moves (R/U/F/L/D/B and double/inverse variants) instead of 9
- 54 faces instead of 24
- max_length = 80 instead of 50
- Default intervention layers h.12, h.13, h.14 (3 consecutive layers ending
  one layer before the read-out h.15 — strict structural port of workshop's
  h.4, h.5, h.6 with h.7 read-out on an 8-layer model)
- Bugfix: layer-number parse uses int(layer.split(".")[-1]) instead of
  int(layer[-1]) so h.10..h.15 work correctly
- Optimal-length lookup: replaces complete_data[state] with a wrapper that
  checks a precomputed JSON cache first, then falls back to on-demand twophase
  solver, then writes the new value back to the cache. Cache file is shared
  with claude_precompute_optimal_lengths_333.py.

Output: a JSON of intervention metrics keyed by (init_moves_away, timestep),
mirroring the 222 output schema for direct comparability with workshop Figure 3.

Usage example:
    python3 claude_333_fig4/claude_intervene_333.py \\
        --model_path ${DATA_ROOT}/models_333/fig4/sft_seed_200_pretrain_fig4_d1d2 \\
        --probe_dir  ${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_333_uniform_fig4 \\
        --output_dir ${REPO}/claude_333_fig4/intervene_results
"""
import os
import sys
import json
import argparse
from itertools import groupby

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel
from datasets import load_dataset, DatasetDict
import einops
from fancy_einsum import einsum

# Ensure CWD is the cubeLM repo so twophase finds its pruning tables on import.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_REPO_ROOT)
sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, "${LEGACY_REPO}/final_probes")  # for intervene_utils

from intervene_utils import add_intervene_hooks, remove_hooks
from record_utils import record_activations
from moves_333 import apply_moves, apply_move


# ============================================================
# Vocab + move definitions (3x3x3)
# ============================================================
vocab = {
    "r": 0, "u": 1, "f": 2, "l": 3, "d": 4, "b": 5,
    "R": 6, "RR": 7, "RRR": 8,
    "U": 9, "UU": 10, "UUU": 11,
    "F": 12, "FF": 13, "FFF": 14,
    "L": 15, "LL": 16, "LLL": 17,
    "D": 18, "DD": 19, "DDD": 20,
    "B": 21, "BB": 22, "BBB": 23,
    "<|endoftext|>": 24,
}
vocab_size = len(vocab)
max_length = 80
n_faces = 54
n_colors = 6

POSSIBLE_MOVES = [
    "R", "RR", "RRR", "U", "UU", "UUU", "F", "FF", "FFF",
    "L", "LL", "LLL", "D", "DD", "DDD", "B", "BB", "BBB",
]


# ============================================================
# Optimal-length lookup
# (read-only cache of TRUE optimal lengths produced by the hkociemba optimal
#  solver under pypy3 via claude_precompute_optimal_lengths_333.py.)
#
# DESIGN: this cache MUST contain only true-optimal values. Twophase results
# are systematically too long (in a 200-state sample, 76% of twophase results
# overshot optimal — many by 6+ moves), which would silently corrupt the
# intervention metric. So on a cache miss we DO NOT write the live-solver
# result back to the optimal cache file. We instead log the miss and use
# twophase as a per-call fallback (with the inaccuracy that implies). For
# strict correctness, precompute the full coverage set first.
# ============================================================
DEFAULT_CACHE_PATH = "${DATA_ROOT}/cubeLM/optimal_lengths_333_cache.json"

# Lazy-loaded globals — populated in main()
_cache = None
_cache_path = None
_solver = None
_n_misses = 0
_n_warned_misses = 0
_MAX_WARN_MISSES = 5  # print at most this many miss warnings


def _load_cache(path):
    global _cache, _cache_path
    _cache_path = path
    if os.path.exists(path):
        with open(path) as f:
            _cache = json.load(f)
    else:
        _cache = {}
    print(f"Loaded optimal-length cache from {path}: {len(_cache)} entries")
    if len(_cache) == 0:
        print(f"  WARNING: cache is empty. All states will fall through to live "
              f"twophase solver (which is INACCURATE — overshoots true optimal). "
              f"Run claude_precompute_optimal_lengths_333.py under pypy3 first for "
              f"correct results.")


def _load_solver():
    """Lazy-import twophase only when we actually need to live-solve a miss."""
    global _solver
    if _solver is None:
        import twophase.solver as sv
        _solver = sv
    return _solver


def get_optimal_length(state_str):
    """
    Return the optimal solution length for state_str.

    Lookup order:
      1. JSON cache hit (true optimal from pypy3 precompute) -> instant, accurate.
      2. Live twophase fallback -> fast, but APPROXIMATE (≥ optimal). Logged.

    Fallback results are NEVER written back to the cache file (would corrupt
    the optimal cache). Tracks miss count for end-of-run reporting.

    Raises KeyError on live-solver failure.
    """
    global _n_misses, _n_warned_misses
    if _cache is None:
        raise RuntimeError("get_optimal_length called before cache initialized")

    if state_str in _cache:
        return _cache[state_str]

    _n_misses += 1
    if _n_warned_misses < _MAX_WARN_MISSES:
        _n_warned_misses += 1
        print(f"  CACHE MISS #{_n_misses} on state {state_str[:24]}... — falling back "
              f"to live twophase (APPROXIMATE)")
        if _n_warned_misses == _MAX_WARN_MISSES:
            print(f"  (further miss warnings suppressed; total count reported at end)")

    sv = _load_solver()
    facelet = state_str.upper()
    sol = sv.solve(facelet, 20, 2)
    if not sol or sol.lower().startswith("error"):
        raise KeyError(f"twophase solver failed for state: {state_str[:24]}...")
    parts = [p for p in sol.strip().split() if not (p.startswith("(") and p.endswith(")"))]
    return len(parts)


def report_cache_stats():
    """Print cache miss summary at end of run. Call this from main()."""
    print(f"\n=== Cache statistics ===")
    print(f"  Total live-solver fallbacks (cache misses): {_n_misses}")
    if _n_misses > 0:
        print(f"  These were solved via TWOPHASE (≥ true optimal). For strict")
        print(f"  optimal correctness, expand the precompute coverage to include")
        print(f"  the states reported above and re-run intervention.")


# ============================================================
# Move classification (mirrors intervene.py test_move + get_all_good_moves)
# ============================================================
def test_move(prompt_state, move):
    """Apply `move` to `prompt_state` and classify whether it reduces optimal distance.
    Returns "good", "neutral", or "bad". Raises if solver fails or move invalid.
    """
    opt_sol_len = get_optimal_length(prompt_state)
    new_state = apply_move(prompt_state, move)
    new_sol_len = get_optimal_length(new_state)
    if new_sol_len < opt_sol_len:
        return "good"
    elif new_sol_len == opt_sol_len:
        return "neutral"
    else:
        return "bad"


def get_all_good_moves(prompt_state):
    """Return moves whose post-state has strictly smaller optimal length."""
    opt_sol_len = get_optimal_length(prompt_state)
    good_moves = []
    for move in POSSIBLE_MOVES:
        try:
            new_sol_len = get_optimal_length(apply_move(prompt_state, move))
        except (KeyError, AssertionError):
            continue
        if new_sol_len < opt_sol_len:
            good_moves.append(move)
    return good_moves


# ============================================================
# Tokenization (matches workshop intervene.py and intermediate_states.py)
# ============================================================
def tokenizer_encode(text, vocab, max_length):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    for j in range(len(text)):
        old_text = text[j]
        new_text = []
        store = ""
        for i in range(len(old_text)):
            if old_text[i].islower():
                new_text.append(old_text[i])
            else:
                if i != len(old_text) - 1 and old_text[i] == old_text[i + 1]:
                    store += old_text[i]
                else:
                    store += old_text[i]
                    new_text.append(store)
                    store = ""
        text[j] = new_text

    inputs = dict()
    inputs["input_ids"] = []
    inputs["attention_mask"] = []
    for i in text:
        inputs["input_ids"].append(
            [vocab[w] for w in i] +
            [vocab["<|endoftext|>"] for _ in range(max_length - len(i))]
        )
        inputs["attention_mask"].append(
            [1 for _ in i] + [0 for _ in range(max_length - len(i))]
        )
    inputs["input_ids"] = torch.tensor(inputs["input_ids"], device=device)
    inputs["attention_mask"] = torch.tensor(inputs["attention_mask"], device=device)
    inputs["labels"] = inputs["input_ids"].clone()
    return inputs


def get_data(data_path, vocab, init_moves_away):
    """Load test CSV, encode, and filter to scrambles whose solution has exactly
    `init_moves_away` tokens. Mirrors intervene.py's get_data."""
    def encode(examples):
        combined_text = []
        for i in range(max(len(examples["scramble"]), len(examples["solution"]))):
            examples["scramble"][i] = examples["scramble"][i].lower()
            if not (examples["solution"][i]):
                examples["solution"][i] = ""
            combined_text.append(examples["scramble"][i] + examples["solution"][i])
        return tokenizer_encode(combined_text, vocab, max_length=max_length)

    dataset = load_dataset("csv", data_files=data_path)
    dataset = dataset.map(encode, batched=True)
    dataset = dataset.filter(
        lambda example: len(["".join(g) for _, g in groupby(example["solution"])])
        == init_moves_away
    )
    return dataset


def get_model(model_path, device):
    model = GPT2LMHeadModel.from_pretrained(model_path)
    model.to(device)
    return model


# ============================================================
# Driver — mirrors intervene.py main()
# ============================================================
@torch.no_grad()
def main(config):
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    gpt2 = get_model(config["model_path"], device)
    print(f"Loaded model: {config['model_path']}")

    dataset = get_data(config["data_path"], vocab, config["init_moves_away"])
    print(f"Loaded data: {config['data_path']} (init_moves_away={config['init_moves_away']})")

    idx2vocab = {v: k for k, v in vocab.items()}

    record_module_names = config["record_module_names"]
    n_layers_intervened = len(record_module_names)
    timestep = config["timestep"]

    # Last transformer block in the model — used for reading-out the cube-state probe.
    # 16-layer model -> "transformer.h.15"
    n_total_layers = gpt2.config.n_layer
    last_layer_name = f"transformer.h.{n_total_layers - 1}"

    # ===== Probe load =====
    # Probe shape: [d_model, n_layers_in_probe, n_faces, n_colors] = [1024, 16, 54, 6]
    model_basename = config["model_path"].rstrip("/").split("/")[-1]
    probe_path = f"{config['probe_dir']}/{model_basename}_timestep_{timestep}.pth"
    probe = torch.load(probe_path, map_location=device)
    print(f"Loaded probe: {probe_path}, shape={tuple(probe.shape)}")

    # ===== Counters =====
    orig_good = 0
    good = 0
    total = 0
    state_matches_orig_state = 0
    state_matches_orig_state_percent = 0.0
    pred_state_matches_target_state = 0
    pred_state_matches_target_state_percent = 0.0
    pred_move_matches_orig_move = 0
    pred_move_good_for_orig_state = 0
    pred_move_matches_target_pred = 0
    sum_prob_mass_diff = 0.0
    sum_best_good_move_diff = 0.0
    sum_prob_mass_ratio = 0.0
    sum_best_good_move_ratio = 0.0

    # ===== Intervention loop (batches of 2 → src,dst pairs) =====
    for example in dataset["train"].iter(batch_size=2):
        if len(example["scramble"]) < 2:
            break

        for src_idx, dst_idx in ((0, 1), (1, 0)):
            if total >= config["max_interventions"]:
                break

            input_ids = torch.tensor(
                example["input_ids"], device=device, dtype=torch.long
            )[:, : n_faces + timestep]
            src_input_id = input_ids[src_idx].unsqueeze(0)
            target_input_id = input_ids[dst_idx].unsqueeze(0)

            # Build groundtruth cube state at this timestep for both src and dst.
            cube_state = [
                [
                    vocab[sq]
                    for sq in apply_moves(
                        example["scramble"][i_scramble],
                        [
                            "".join(g)
                            for g in (
                                list(g)
                                for _, g in groupby(example["solution"][i_scramble])
                            )
                            if "".join(g)
                        ][:timestep],
                    )
                ]
                for i_scramble in range(len(example["scramble"]))
            ]

            orig_scramble = apply_moves(
                example["scramble"][src_idx],
                [
                    "".join(g)
                    for g in (list(g) for _, g in groupby(example["solution"][src_idx]))
                    if "".join(g)
                ][:timestep],
            )
            target_scramble = apply_moves(
                example["scramble"][dst_idx],
                [
                    "".join(g)
                    for g in (list(g) for _, g in groupby(example["solution"][dst_idx]))
                    if "".join(g)
                ][:timestep],
            )

            # Skip pairs that share any "good move" (per workshop).
            try:
                src_good = set(get_all_good_moves(orig_scramble))
                tgt_good = set(get_all_good_moves(target_scramble))
            except Exception as e:
                print(f"  WARN solver issue computing good_moves: {e}; skipping pair")
                continue
            if len(src_good.intersection(tgt_good)) > 0:
                continue

            # ===== Forward passes (no intervention) — get original predictions =====
            logits = gpt2(input_ids=src_input_id).logits.clone()
            src_probs_before = logits[0, -1].softmax(-1)
            pred = src_probs_before.argmax(-1)

            logits = gpt2(input_ids=target_input_id).logits.clone()
            pred_target = logits[0, -1].softmax(-1).argmax(-1)

            # Decode model's predicted cube state from the LAST transformer block.
            with record_activations(gpt2, [last_layer_name]) as recording:
                logits = gpt2(input_ids=src_input_id).logits.clone()
            assert pred == logits[0, -1].softmax(-1).argmax(-1)

            residual_stream = recording[last_layer_name][0].squeeze()
            probe_out = einsum(
                "d_model, d_model n_faces n_colors -> n_faces n_colors",
                residual_stream[-1, :],
                probe[:, -1, ...],   # last layer slice of the probe
            )
            orig_cube_state = probe_out.log_softmax(dim=-1).argmax(-1).tolist()

            # ===== Apply intervention hooks at chosen layers =====
            hooks = []
            for layer in record_module_names:
                # FIX: split-on-dot for h.10..h.15 (h[-1] only catches single-digit indices)
                layer_num = int(layer.split(".")[-1])
                hooks.extend(
                    add_intervene_hooks(
                        gpt2,
                        [layer],
                        probe[:, layer_num, ...],
                        cube_state[src_idx],
                        cube_state[dst_idx],
                        config["margin"],
                    )
                )

            # ===== Forward pass with hooks active =====
            with record_activations(gpt2, [last_layer_name]) as recording:
                hacked_logits = gpt2(input_ids=src_input_id).logits.clone()
            remove_hooks(hooks)

            # Decode model's "hacked" cube state from the last block (post-intervention).
            residual_stream = recording[last_layer_name][0].squeeze()
            probe_out = einsum(
                "d_model, d_model n_faces n_colors -> n_faces n_colors",
                residual_stream[-1, :],
                probe[:, -1, ...],
            )
            hacked_cube_state = probe_out.log_softmax(dim=-1).argmax(-1).tolist()

            hacked_probs = hacked_logits[0, -1].softmax(-1)
            hacked_pred = hacked_probs.argmax(-1)

            # ===== Metrics =====
            try:
                good_hack = test_move(target_scramble, idx2vocab[hacked_pred.item()])
            except Exception:
                good_hack = "invalid_move"
            if good_hack == "good":
                good += 1
            total += 1

            if cube_state[dst_idx] == hacked_cube_state:
                pred_state_matches_target_state += 1
            pred_state_matches_target_state_percent += (
                sum(cube_state[dst_idx][sq] == hacked_cube_state[sq] for sq in range(n_faces)) / n_faces
            )

            if orig_cube_state == cube_state[src_idx]:
                state_matches_orig_state += 1
            state_matches_orig_state_percent += (
                sum(orig_cube_state[sq] == cube_state[src_idx][sq] for sq in range(n_faces)) / n_faces
            )

            try:
                orig_good_move = test_move(orig_scramble, idx2vocab[pred.item()])
            except Exception:
                orig_good_move = "invalid_move"
            if orig_good_move == "good":
                orig_good += 1

            if idx2vocab[hacked_pred.item()] == idx2vocab[pred.item()]:
                pred_move_matches_orig_move += 1

            try:
                if test_move(orig_scramble, idx2vocab[hacked_pred.item()]) == "good":
                    pred_move_good_for_orig_state += 1
            except Exception:
                pass

            if idx2vocab[hacked_pred.item()] == idx2vocab[pred_target.item()]:
                pred_move_matches_target_pred += 1

            # Probability-mass metrics over target-good moves
            try:
                target_good_moves = list(tgt_good)
                if len(target_good_moves) > 0:
                    good_ids = [vocab[m] for m in target_good_moves]
                    good_ids_t = torch.tensor(good_ids, device=device, dtype=torch.long)

                    before_mass = src_probs_before[good_ids_t].sum().item()
                    after_mass = hacked_probs[good_ids_t].sum().item()
                    sum_prob_mass_diff += (after_mass - before_mass)

                    best_rel_idx = torch.argmax(hacked_probs[good_ids_t]).item()
                    best_token_id = good_ids_t[best_rel_idx].item()
                    sum_best_good_move_diff += (
                        hacked_probs[best_token_id] - src_probs_before[best_token_id]
                    ).item()

                    orig_good_moves = list(src_good)
                    if len(orig_good_moves) > 0:
                        orig_good_ids = [vocab[m] for m in orig_good_moves]
                        orig_good_ids_t = torch.tensor(orig_good_ids, device=device, dtype=torch.long)

                        target_mass_after = hacked_probs[good_ids_t].sum().item()
                        orig_mass_after = hacked_probs[orig_good_ids_t].sum().item()
                        if orig_mass_after > 0.0:
                            sum_prob_mass_ratio += (target_mass_after / orig_mass_after)

                        best_target_after = hacked_probs[good_ids_t].max().item()
                        best_orig_after = hacked_probs[orig_good_ids_t].max().item()
                        if best_orig_after > 0.0:
                            sum_best_good_move_ratio += (best_target_after / best_orig_after)
            except Exception:
                pass

            if total >= config["max_interventions"]:
                break

        if total >= config["max_interventions"]:
            break

    if total == 0:
        return {}

    return {
        "Original move Good %": orig_good / total,
        "Pred move Good for target state %": good / total,
        "Pred move matches original move %": pred_move_matches_orig_move / total,
        "Pred move is good for original state %": pred_move_good_for_orig_state / total,
        "Original probe state matches original state %": state_matches_orig_state / total,
        "Avg percentage Original probe state matches original state %": state_matches_orig_state_percent / total,
        "Pred state matches target state %": pred_state_matches_target_state / total,
        "Avg percentage Pred state matches target state %": pred_state_matches_target_state_percent / total,
        "Pred move matches target state's model pred %": pred_move_matches_target_pred / total,
        "Avg diff in prob mass on target-good moves": sum_prob_mass_diff / total,
        "Avg diff in prob of best target-good move": sum_best_good_move_diff / total,
        "Avg ratio prob mass (target-good/original-good) after": sum_prob_mass_ratio / total,
        "Avg ratio best good-move prob (target/original) after": sum_best_good_move_ratio / total,
        "total": total,
    }


# ============================================================
# CLI
# ============================================================
def get_cli_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True,
                   help="HF model directory (e.g., .../sft_seed_200_pretrain_fig4_d1d2)")
    p.add_argument("--probe_dir", required=True,
                   help="Probe directory (e.g., .../intermediate_states_probes_<user>_models_333_uniform_fig4)")
    p.add_argument("--output_dir", required=True,
                   help="Where to write the {model}_margin_{m}.json results JSON")
    p.add_argument("--data_path", default="${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_test_3_150starts_uniform_leq11.csv")
    p.add_argument("--cache_path", default=DEFAULT_CACHE_PATH)
    p.add_argument("--margins", default="1",
                   help="Comma-separated list of margin values to sweep (e.g., '0.5,1,2'). Default '1'.")
    p.add_argument("--max_interventions", type=int, default=1000)
    p.add_argument("--init_moves_min", type=int, default=3)
    p.add_argument("--init_moves_max", type=int, default=11,
                   help="Inclusive upper bound on init_moves_away. Default 11 matches the workshop 2x2x2 cap. "
                        "We CAN'T extend to 3x3x3's God's number (20) because the optimal solver grows "
                        "exponentially in cube distance: d=15 takes ~200ms, d=16 takes ~3s, d=17 takes minutes, "
                        "d≥18 takes hours per cube. Capping at 11 keeps every post-move state at d≤12 (sub-100ms).")
    p.add_argument("--intervention_layers", default="transformer.h.12,transformer.h.13,transformer.h.14",
                   help="Comma-separated layer names to intervene on. Default mirrors workshop's "
                        "3-consecutive-layers-ending-one-before-readout structure (h.4,5,6 of 8-layer "
                        "→ h.12,13,14 of 16-layer).")
    return p.parse_args()


def _parse_layers(s):
    return [x.strip() for x in s.split(",") if x.strip()]


def _parse_margins(s):
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(float(tok) if "." in tok else int(tok))
    return out


if __name__ == "__main__":
    args = get_cli_args()

    os.makedirs(args.output_dir, exist_ok=True)
    _load_cache(args.cache_path)

    margins = _parse_margins(args.margins)
    record_module_names = _parse_layers(args.intervention_layers)
    print(f"Margins to sweep: {margins}")
    print(f"Intervention layers: {record_module_names}")

    for margin in margins:
        data = dict()
        # Incremental save path — flushed after every init_moves_away bin so a TIMEOUT
        # doesn't wipe all the work. Final save (after loop) is still done below.
        out_name = args.model_path.rstrip("/").split("/")[-1]
        incremental_path = os.path.join(args.output_dir, f"{out_name}_margin_{margin}.json")
        for init_moves_away in range(args.init_moves_min, args.init_moves_max + 1):
            data[str(init_moves_away)] = dict()
            for timestep in range(init_moves_away):
                config = {
                    "model_path": args.model_path,
                    "data_path": args.data_path,
                    "probe_dir": args.probe_dir,
                    "record_module_names": record_module_names,
                    "max_interventions": args.max_interventions,
                    "init_moves_away": init_moves_away,
                    "timestep": timestep,
                    "margin": margin,
                }
                print(f"\n=== init_moves_away={init_moves_away}, timestep={timestep}, margin={margin} ===")
                data[str(init_moves_away)][str(timestep)] = main(config)
            # Flush after each init_moves_away — atomically via tmp+rename so
            # we never leave a partially-written file even if killed mid-write.
            tmp_path = incremental_path + ".tmp"
            with open(tmp_path, "w") as f:
                f.write(json.dumps(data, indent=4))
            os.replace(tmp_path, incremental_path)
            print(f"  [incremental save after init_moves_away={init_moves_away}] -> {incremental_path}")

        # Save per-margin results JSON
        out_name = args.model_path.rstrip("/").split("/")[-1]
        out_path = os.path.join(args.output_dir, f"{out_name}_margin_{margin}.json")
        with open(out_path, "w") as f:
            f.write(json.dumps(data, indent=4))
        print(f"\nSaved: {out_path}")

    report_cache_stats()
    print("Done.")
