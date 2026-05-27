# CubeLM — Code

Anonymized code release for the paper. Every script that produced a
paper result is included; nothing else. All identifying paths,
usernames, emails, account codes, cluster names, and institutional
references have been scrubbed and replaced with the placeholders
listed below.

## Placeholders used in the code

| Placeholder        | Meaning                                                        |
|--------------------|----------------------------------------------------------------|
| `${REPO}`          | repository root on your machine                                |
| `${DATA_ROOT}`     | root directory for data and model checkpoints                  |
| `${LEGACY_REPO}`   | root directory for the probing / intermediate-states subproject |
| `${HOME}`          | user home directory                                            |
| `<user>`           | author's username (scrubbed)                                   |
| `<email>`          | author's email (scrubbed)                                      |
| `<cluster>`        | cluster name (scrubbed)                                        |
| `<institution>`    | institutional affiliation (scrubbed)                           |
| `<anon>`           | anonymized GitHub user                                         |

The launch scripts use `${REPO}`, `${DATA_ROOT}`, etc. as shell
variables; before running, set them in your environment or edit the
launch scripts to your paths. SLURM mail / account directives have
been commented out and parameterized — uncomment and fill in your own
values for your scheduler.

## Top-level layout

```
paper_code/
├── cubeLM/                 Core package (model, dataset, tokenizer, utils)
├── train_2x2x2/            Core training code for the 2×2×2 cube
├── train_3x3x3/            Core training code for the 3×3×3 cube
├── data_allocation/        Data-allocation experiments (RQ3, §5)
│   ├── 2x2x2_pretrain_amount/   "Fixed SFT, varying pretrain" (§5.1)
│   ├── 2x2x2_budget_split/      "Pretrain:SFT ratio sweep" (§5.2)
│   ├── 3x3x3_pretrain_amount/   Same, on the 3×3×3 ≤11 subset
│   └── 3x3x3_budget_split/      Same, on the 3×3×3 ≤11 subset
├── probing/                Linear-probe training + evaluation (§2, §3, §5)
├── intervention/           Causal intervention experiments (§3, App. C)
│   ├── 2x2x2/
│   └── 3x3x3/
├── plots/                  Scripts that produce paper figures
├── requirements.txt        Pinned Python dependencies
└── README.md
```

The `cubeLM/` package is imported by every training / inference
script; everything else depends on it.

## Per-pipeline conventions

Each `data_allocation/*/` directory contains the full pipeline for
one of the four data-allocation experiments. The conventions are:

| File                              | Stage                              |
|-----------------------------------|------------------------------------|
| `generate_splits.py`              | Build data splits                  |
| `pretrain.py`                     | Pretraining                        |
| `train.py`                        | SFT                                |
| `grpo_train.py`                   | GRPO post-training                 |
| `push_to_hub.py`                  | Convert checkpoints to HF format   |
| `claude_inference.py`             | Test-set inference                 |
| `claude_intermediate_states.py`   | Probe training (hidden states)     |
| `claude_plot_*.py`                | Per-pipeline figure production     |
| `launch_*.sh`                     | SLURM launchers                    |

The launchers iterate over the ratio / epoch grid described in the
paper (§5.1, §5.2). Each launcher writes logs into a `logs/`
subdirectory under the pipeline's own folder.

## Reproducing a result, end-to-end

For a single data-allocation experiment:

1. `python generate_splits.py` — partition the data pool.
2. `bash launch_pretrain.sh` — pretrain the world models.
3. `bash launch_sft.sh` — SFT on top of each pretrain checkpoint.
4. `bash launch_grpo.sh` — GRPO from each SFT checkpoint.
5. `python push_to_hub.py` — convert checkpoints to HuggingFace format.
6. `bash launch_inference.sh` — evaluate all checkpoints.
7. `bash launch_probes.sh` — train linear probes on hidden states.
8. `python claude_plot_inference.py` / `claude_plot_probes.py` —
   produce the per-pipeline plots.

The 2×2×2 and 3×3×3 base training scripts in `train_2x2x2/` and
`train_3x3x3/` use the same 8-stage pipeline; the `data_allocation/`
pipelines are specializations with ratio / epoch grids.

## Intervention experiments

`intervention/2x2x2/intervene.py` runs the causal-intervention sweep
on the 2×2×2 model. `intervention/3x3x3/intervene_333.py` is the
3×3×3 equivalent (with `precompute_optimal_lengths.py` to build the
3×3×3 optimal-length lookup tables used during intervention scoring).

## Probing

`probing/intermediate_states.py` trains the linear probes on hidden
states. `probing/get_probe_accuracy_metric.py` computes the
mean-last-4-layer probe-accuracy metric used in the paper.

## Plot scripts → paper figures

| Paper location                        | Script                                                                |
|---------------------------------------|-----------------------------------------------------------------------|
| §2 probe panel                        | `plots/make_probe_figure.py`                                          |
| §3 + App. C: 2×2 intervention         | `plots/make_intervene_222.py`                                         |
| §3 + App. C: 3×3 intervention         | `plots/make_333_intervene.py` (plot) + `plots/make_intervene_333.py` (aggregation) |
| §4: 9-config GRPO lineplots           | `train_3x3x3/claude_plot_inference.py`                                |
| §4: probe ↔ GRPO scatter              | `plots/make_probe_grpo_binned.py`                                     |
| §5.1: data-allocation accuracy        | `data_allocation/*_pretrain_amount/claude_plot_inference.py`          |
| §5.1: probe saturation                | `data_allocation/*_pretrain_amount/claude_plot_probes.py`             |
| §5.2: budget-split accuracy           | `data_allocation/*_budget_split/claude_plot_inference.py`             |

The 3×3 intervention pipeline runs in two stages: `make_intervene_333.py`
reads per-model JSONs from `intervene_results/` and aggregates them per
training strategy and per cube distance; the aggregated table is then
written to a CSV that `make_333_intervene.py` consumes to produce the
paper-styled figures.

## Seeds and reproducibility

- Nine-configuration experiments (§4): five seeds (100, 200, 300,
  400, 500).
- Data-allocation experiments (§5): a single seed (42), as noted in
  the Limitations section.

## Notes

- All pipelines log via Weights & Biases in offline mode; no data is
  uploaded automatically. To use a hosted W&B project, point
  `WANDB_DIR` and run `wandb sync` after training.
