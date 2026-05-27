"""
Precompute solver-distance lookups for 3x3x3 intervention experiments.

Supports TWO solver backends, selected via --solver (or env SOLVER_333):
  optimal  — hkociemba RubiksCube-OptimalSolver. Returns TRUE optimal length.
             Requires pypy3 + pre-built tables in
             ${DATA_ROOT}/cubeLM/optimal_solver_3x3x3/.
             Build the tables once via that directory's build_tables_della.sh.
             Per-call latency: sub-millisecond for ≤12-move cubes.
  twophase — hkociemba RubiksCube-TwophaseSolver (the `twophase` PyPI pkg).
             Near-optimal: returned length ≥ true optimal, sometimes +1-3
             moves. Runs under CPython, uses pre-built tables in
             ${REPO}/twophase/. Safer fallback if pypy is broken.

Why optimal is preferred for our intervention metric:
- The metric "predicted move is good for target state" needs a faithful
  comparison: post-move-distance vs. target-state-distance. Twophase can
  overshoot, leading to false negatives.
- For our state distribution (init_moves_away ≤ 11), the optimal solver runs
  in essentially the same wall-time as twophase (sub-ms per call), so there
  is no speed reason to accept the near-optimal answer.

Why precompute?
- The intervention script needs the solver-distance of every state reached by
  applying each of 18 candidate moves to each test scramble. Hundreds of
  thousands of calls.
- Doing them at intervention time mixes CPU-bound solver work with GPU-bound
  PyTorch work, AND the intervention script runs under CPython (transformers
  doesn't run on pypy), so cleaner to precompute the full lookup once under
  pypy3+optimal, write JSON, and have the intervention script consume it.

State-format conversion:
- Both solvers expect 54-char URFDLB facelet strings (uppercase).
- Our state strings (from `moves_333.apply_moves`) are lowercase but the
  per-face order matches URFDLB. So conversion is just `.upper()`.

Output:
- JSON cache: {state_str: solver_length} keyed on the 54-char lowercase state.
- Default cache PATH differs per solver — see DEFAULT_CACHE_* below — so
  optimal and twophase results don't clobber each other.

Behavior:
- Idempotent: skips states already in the cache.
- Checkpointed: flushes cache every CHECKPOINT_EVERY new entries.
- Filters source states to optimal-distance d ≤ 10 (post-move ≤ 11).

Usage:
  # optimal (recommended) — must be invoked with pypy3:
  ${HOME}/opt/bin/pypy3 claude_333_fig4/claude_precompute_optimal_lengths_333.py --solver optimal

  # twophase (legacy) — cpython, no pypy needed:
  python3 claude_333_fig4/claude_precompute_optimal_lengths_333.py --solver twophase

  # benchmark / smoke test (works with either solver):
  python3 claude_333_fig4/claude_precompute_optimal_lengths_333.py --solver twophase --benchmark --n 200
"""
import os
import sys
import json
import csv
import time
import random
import argparse
from itertools import groupby


MOVES_333 = [
    "R", "RR", "RRR", "U", "UU", "UUU", "F", "FF", "FFF",
    "L", "LL", "LLL", "D", "DD", "DDD", "B", "BB", "BBB",
]

DEFAULT_TEST_CSV = "${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_test_3_150starts_uniform_leq11.csv"
DEFAULT_CACHE_OPTIMAL = "${DATA_ROOT}/cubeLM/optimal_lengths_333_cache.json"
DEFAULT_CACHE_TWOPHASE = "${DATA_ROOT}/cubeLM/twophase_lengths_333_cache.json"
OPTIMAL_TABLES_DIR = "${DATA_ROOT}/cubeLM/optimal_solver_3x3x3"
TWOPHASE_TABLES_DIR = "${REPO}"  # twophase pkg looks for tables in CWD/twophase/
CHECKPOINT_EVERY = 1000

# twophase-only knobs. max_length=20 caps at God's Number. timeout=2 sec is plenty
# for ≤11-move states where twophase typically returns near-optimal in <100ms.
TWOPHASE_SOLVE_MAX_LENGTH = 20
TWOPHASE_SOLVE_TIMEOUT = 2


# ------------------------------------------------------------
# Solver dispatch — picks backend, sets up CWD, returns a `solve(state)` callable
# that returns an int length (or None on solver failure).
# ------------------------------------------------------------
def init_solver(name):
    """Initialize the chosen solver backend; returns (solve_fn, default_cache_path)."""
    if name == "optimal":
        # The optimal solver's pruning tables live in OPTIMAL_TABLES_DIR.
        # Both the bare-source layout and the installed `optimal` package look for
        # tables in CWD, so we chdir there before importing anything from the
        # solver. (We also keep a sys.path entry so `import face` resolves to
        # the local source if needed.)
        if not os.path.isfile(os.path.join(OPTIMAL_TABLES_DIR, "phase1x24_prun")):
            raise RuntimeError(
                f"Optimal solver tables not found in {OPTIMAL_TABLES_DIR}. "
                f"Run {OPTIMAL_TABLES_DIR}/build_tables_della.sh first."
            )
        os.chdir(OPTIMAL_TABLES_DIR)
        sys.path.insert(0, OPTIMAL_TABLES_DIR)
        import face  # break cubie<->face circular import
        try:
            import optimal.solver as _sv   # PyPI install (recommended path)
        except ImportError:
            import solver as _sv           # bare-source fallback
        def _solve(state_str):
            facelet = state_str.upper()
            return parse_solution_length(_sv.solve(facelet))
        return _solve, DEFAULT_CACHE_OPTIMAL

    elif name == "twophase":
        # twophase looks for `./twophase/move_*` etc. — repo root has that.
        os.chdir(TWOPHASE_TABLES_DIR)
        import twophase.solver as _sv
        def _solve(state_str):
            facelet = state_str.upper()
            sol = _sv.solve(facelet, TWOPHASE_SOLVE_MAX_LENGTH, TWOPHASE_SOLVE_TIMEOUT)
            return parse_solution_length(sol)
        return _solve, DEFAULT_CACHE_TWOPHASE

    else:
        raise ValueError(f"Unknown solver: {name!r}. Expected 'optimal' or 'twophase'.")


# ------------------------------------------------------------
# Cache I/O.
# ------------------------------------------------------------
def load_cache(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def save_cache(cache, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f)
    os.replace(tmp, path)


# ------------------------------------------------------------
# Solver wrapper.
# ------------------------------------------------------------
def parse_solution_length(solver_output):
    """Both solvers return strings like:
        twophase: "U R2 F D' (4f)"         — solution + "(Nf)" suffix
        optimal:  "U1 R2 F1 D3 (4f*)"      — solution + "(Nf*)" suffix
    or "(0f)" / "(0f*)" for the solved state
    or "Error..." on failure (timeout, invalid state, etc.)
    Count the move tokens (drop the "(Nf)" / "(Nf*)" suffix).
    """
    if not solver_output or solver_output.lower().startswith("error"):
        return None  # caller decides what an unsolvable result means
    parts = solver_output.strip().split()
    parts = [p for p in parts if not (p.startswith("(") and p.endswith(")"))]
    return len(parts)


# ------------------------------------------------------------
# Reading + filtering test CSV.
# ------------------------------------------------------------
def parse_solution_string(sol_str):
    """Solution column may be space-separated tokens (e.g., 'RRR U F') or
    concatenated runs of uppercase chars (e.g., 'RRRUF'). Return the move count.
    """
    if not sol_str:
        return 0
    if " " in sol_str:
        return len(sol_str.split())
    # Concatenated form: tokenize char-by-char where each contiguous same-letter
    # run of length up to 3 is one token (4+ shouldn't appear in canonical data).
    tokens = []
    i = 0
    while i < len(sol_str):
        c = sol_str[i]
        j = i
        while j < len(sol_str) and sol_str[j] == c:
            j += 1
        run = sol_str[i:j]
        for k in range(0, len(run), 3):
            tokens.append(run[k:k + 3])
        i = j
    return len(tokens)


def load_test_scrambles(csv_path, max_scrambles=None, max_dist=10):
    """Yield (scramble_state_str, src_distance) for source states with d ≤ max_dist."""
    out = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            scramble = row["scramble"].replace(" ", "")
            d = parse_solution_string(row.get("solution") or "")
            if 0 < d <= max_dist:
                out.append((scramble, d))
            if max_scrambles is not None and len(out) >= max_scrambles:
                break
    return out


# ------------------------------------------------------------
# Enumerate every state the intervention sweep will query.
#
# The intervention loop, for each scramble S with solution [m_1..m_N]:
#   - for timestep t in range(N):
#       prompt_state = apply_moves(S, m_1..m_t)
#       lookup get_optimal_length(prompt_state)
#       for mv in 18 possible moves:
#           post = apply_move(prompt_state, mv)
#           lookup get_optimal_length(post)
#
# So we need optimal_length for:
#   * every intermediate state along every solution path (the prompt_states)
#   * every state reachable by applying any of 18 moves to any prompt_state
# That's strictly more than "source + 18 post-moves" — it's the full set.
# ------------------------------------------------------------
def enumerate_intervention_states(apply_moves, apply_move, csv_path,
                                  max_scrambles=None, max_dist=11,
                                  init_moves_min=3):
    """Walk the CSV and yield every state the intervention will look up.

    Yields:  state_str  (54-char lowercase facelet)

    Matches the exact iteration in claude_intervene_333.py's main() loop —
    so coverage is guaranteed identical (modulo skip-on-shared-good-moves
    which can only REDUCE the set).
    """
    out = set()
    n_rows = 0
    n_intermediates = 0
    n_post = 0
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            scramble = row["scramble"].lower().replace(" ", "")
            moves = [
                "".join(g)
                for g in (list(g) for _, g in groupby(row.get("solution") or ""))
                if "".join(g)
            ]
            ima = len(moves)
            if not (init_moves_min <= ima <= max_dist):
                continue
            n_rows += 1
            for timestep in range(ima):
                prompt_state = apply_moves(scramble, moves[:timestep])
                if prompt_state not in out:
                    out.add(prompt_state)
                    n_intermediates += 1
                for mv in MOVES_333:
                    try:
                        post = apply_move(prompt_state, mv)
                        if post not in out:
                            out.add(post)
                            n_post += 1
                    except AssertionError:
                        pass
            if max_scrambles is not None and n_rows >= max_scrambles:
                break
    print(f"  CSV rows processed:    {n_rows}")
    print(f"  intermediate states:   {n_intermediates}")
    print(f"  post-move states:      {n_post}")
    print(f"  total unique states:   {len(out)}")
    return out


# ------------------------------------------------------------
# Main precompute routine — comprehensive: covers the exact set of states
# that the intervention loop will look up via get_optimal_length.
# ------------------------------------------------------------
def precompute(solve_fn, apply_move, csv_path, cache_path, max_scrambles=None,
               max_dist=11, checkpoint_every=CHECKPOINT_EVERY):
    # Import apply_moves here so it's resolved against the same path as apply_move
    from moves_333 import apply_moves

    print(f"Loading existing cache: {cache_path}")
    cache = load_cache(cache_path)
    print(f"  starting cache size: {len(cache)}")

    print(f"Enumerating all states the intervention will query from: {csv_path}")
    states = enumerate_intervention_states(apply_moves, apply_move, csv_path,
                                           max_scrambles=max_scrambles,
                                           max_dist=max_dist)

    # Process only states NOT already cached
    to_solve = [s for s in states if s not in cache]
    print(f"  in cache already: {len(states) - len(to_solve)}")
    print(f"  to solve:         {len(to_solve)}")

    n_solved = 0
    n_solver_failed = 0
    t_start = time.time()

    for i, state in enumerate(to_solve):
        d = solve_fn(state)
        if d is None:
            n_solver_failed += 1
            continue
        cache[state] = d
        n_solved += 1

        if (n_solved % checkpoint_every) == 0:
            save_cache(cache, cache_path)
            elapsed = time.time() - t_start
            rate = n_solved / elapsed if elapsed > 0 else 0
            print(f"  [{i + 1}/{len(to_solve)}] solved {n_solved}, "
                  f"rate {rate:.1f} solves/sec, checkpoint @{len(cache)}")

    save_cache(cache, cache_path)
    elapsed = time.time() - t_start
    print(f"\n=== Precompute summary ===")
    print(f"  intervention states enumerated: {len(states)}")
    print(f"  new solver calls:               {n_solved}")
    print(f"  solver failures (None):         {n_solver_failed}")
    print(f"  final cache size:               {len(cache)}")
    print(f"  wall time:                      {elapsed:.1f} sec ({elapsed / 60:.1f} min)")
    if n_solved:
        print(f"  avg latency per new solve:      {elapsed / n_solved * 1000:.1f} ms")


# ------------------------------------------------------------
# Benchmark mode.
# ------------------------------------------------------------
def benchmark(solve_fn, apply_move, csv_path, n=200, max_dist=10):
    print(f"Benchmarking on up to {n} source scrambles from {csv_path}")
    scrambles = load_test_scrambles(csv_path, max_scrambles=None, max_dist=max_dist)
    random.seed(42)
    sample = random.sample(scrambles, min(n, len(scrambles)))

    print(f"  using {len(sample)} scrambles × 18 moves = {len(sample) * 18} solver calls")
    print()

    latencies = []
    t_start = time.time()
    for i, (scramble, _) in enumerate(sample):
        for mv in MOVES_333:
            try:
                post = apply_move(scramble, mv)
            except AssertionError:
                continue
            t0 = time.time()
            _ = solve_fn(post)
            t1 = time.time()
            latencies.append(t1 - t0)
        if (i + 1) % 20 == 0 and latencies:
            avg = sum(latencies) / len(latencies)
            print(f"  [{i + 1}/{len(sample)}] {len(latencies)} solves, avg {avg * 1000:.1f} ms")

    elapsed = time.time() - t_start
    if not latencies:
        print("No latencies collected")
        return
    latencies.sort()
    n = len(latencies)
    print(f"\n=== Latency profile ({n} solver calls, total {elapsed:.1f} sec) ===")
    print(f"  median: {latencies[n // 2] * 1000:.1f} ms")
    print(f"  p90:    {latencies[int(n * 0.90)] * 1000:.1f} ms")
    print(f"  p95:    {latencies[int(n * 0.95)] * 1000:.1f} ms")
    print(f"  p99:    {latencies[int(n * 0.99)] * 1000:.1f} ms")
    print(f"  max:    {latencies[-1] * 1000:.1f} ms")


# ------------------------------------------------------------
# Entry point.
# ------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--solver", default=os.environ.get("SOLVER_333", "optimal"),
                   choices=("optimal", "twophase"),
                   help="Which solver backend to use. Default 'optimal' (requires pypy3). "
                        "Override via env SOLVER_333.")
    p.add_argument("--csv", default=DEFAULT_TEST_CSV)
    p.add_argument("--cache", default=None,
                   help="Cache JSON path. Default: per-solver "
                        "(optimal_lengths_333_cache.json vs twophase_lengths_333_cache.json).")
    p.add_argument("--max_scrambles", type=int, default=None,
                   help="If set, only process the first N source scrambles (smoke testing).")
    p.add_argument("--max_dist", type=int, default=11,
                   help="Filter source scrambles to optimal distance ≤ this. Default 11 covers every "
                        "source the intervention sweep visits (init_moves_away ≤ 11) and keeps post-move "
                        "states at d ≤ 12, which the optimal solver handles in sub-100ms.")
    p.add_argument("--benchmark", action="store_true",
                   help="Run latency benchmark instead of precomputing the full cache.")
    p.add_argument("--n", type=int, default=200,
                   help="Sample size for --benchmark mode.")
    args = p.parse_args()

    print(f"=== Solver backend: {args.solver} ===")
    solve_fn, default_cache = init_solver(args.solver)
    cache_path = args.cache or default_cache
    print(f"  cache path: {cache_path}")

    # `apply_move` lives in the repo root; import AFTER init_solver chdirs
    # (we want both paths discoverable).
    sys.path.insert(0, "${REPO}")
    from moves_333 import apply_move

    if args.benchmark:
        benchmark(solve_fn, apply_move, args.csv, n=args.n, max_dist=args.max_dist)
    else:
        precompute(solve_fn, apply_move, args.csv, cache_path,
                   max_scrambles=args.max_scrambles, max_dist=args.max_dist)


if __name__ == "__main__":
    main()
