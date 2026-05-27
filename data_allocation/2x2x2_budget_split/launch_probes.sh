#!/bin/bash
# Launch probing jobs on 2x2x2 sweep SFT models using claude_intermediate_states.py.
#
# Probes SFT models ONLY (skips pretrain and grpo directories) since probing
# the SFT models answers: "how does probe accuracy vary with pretrain:SFT ratio?"
# This mirrors the workshop paper's Figure 2 probing setup:
#   - all 8 layers (transformer.h.0 .. h.7)
#   - probe trains on random-move sequences (random_seq_on_train=True)
#   - probe evaluates on optimal-solution sequences (random_seq_on_eval=False)
#   - data: 2x2x2 train/test CSVs from ${DATA_ROOT}/gpt2/data222_*
#
# Results land in ${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_222_bell2/
# Probes land in  ${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_222_bell2/
#
# Usage: bash claude_222_sweep/launch_probes.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_222/models_v2"
RESULTS_DIR="${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_222_bell2"
PROBES_DIR="${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_222_bell2"

mkdir -p "$RESULTS_DIR"
mkdir -p "$PROBES_DIR"
mkdir -p ${REPO}/claude_222_sweep/logs

if [ ! -d "$HF_MODELS" ]; then
    echo "ERROR: HF models directory not found: $HF_MODELS"
    echo "  Run 'python claude_222_sweep/push_to_hub.py' first."
    exit 1
fi

submitted=0
skipped_exists=0
skipped_not_sft=0
skipped_in_queue=0

# Cache currently-running/pending job names so resubmission won't duplicate.
IN_FLIGHT=$(squeue -u "$USER" -h -o "%j" 2>/dev/null)

for model_dir in "$HF_MODELS"/*/; do
    # Strip trailing slash so Python's split('/')[-1] in intermediate_states.main()
    # yields the model name (not empty string). This is critical — if empty,
    # all probe .pth files would collide under the name `_timestep_{N}.pth`.
    model_dir="${model_dir%/}"
    model_name=$(basename "$model_dir")

    # Filter: only probe SFT models (skip pretrain and grpo)
    if [[ ! "$model_name" =~ ^sft_r[0-7]of8_epoch[1-5]$ ]]; then
        skipped_not_sft=$((skipped_not_sft + 1))
        continue
    fi

    result_file="${RESULTS_DIR}/${model_name}.json"
    if [ -f "$result_file" ]; then
        echo "SKIP (results exist): $model_name"
        skipped_exists=$((skipped_exists + 1))
        continue
    fi

    # Skip if already running/pending in the queue
    job_name="probe_${model_name}"
    if echo "$IN_FLIGHT" | grep -Fxq "$job_name"; then
        echo "SKIP (in queue): $model_name"
        skipped_in_queue=$((skipped_in_queue + 1))
        continue
    fi

    echo "Submitting probe: $model_name"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=probe_${model_name}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=00:55:00
#SBATCH --export=ALL,MODEL_PATH=${model_dir}
#SBATCH --output=${REPO}/claude_222_sweep/logs/probe_${model_name}.log

module purge
module load anaconda3/2024.6


cd ${REPO}
python3 claude_222_sweep/claude_intermediate_states.py --model_path "\$MODEL_PATH"
EOF
    submitted=$((submitted + 1))
done

echo ""
echo "Summary:"
echo "  Submitted:           $submitted"
echo "  Skipped (exists):    $skipped_exists"
echo "  Skipped (in queue):  $skipped_in_queue"
echo "  Skipped (non-SFT):   $skipped_not_sft"
