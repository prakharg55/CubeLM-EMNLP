#!/bin/bash
# Launch probing jobs on 3x3x3 leq11 sweep SFT models using claude_intermediate_states.py.
#
# Mirrors claude_222_sweep/launch_probes.sh: SFT-only filter, in-queue check,
# skip-if-result-exists, trailing-slash strip. Cluster directives are <cluster>-specific
# (account=rrg-zhijing, h100 GPU, module load python/3.12, venv).
#
# Probes the 40 SFT models only (sft_r{0-7}of8_epoch{1-5}); skips pretrain and grpo.
#
# Results land in:
#   ${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_leq11_sweep/
# Probes land in:
#   ${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_333_leq11_sweep/
#
# Usage: bash claude_333_sweep/launch_probes.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_333/leq11_sweep"
RESULTS_DIR="${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_leq11_sweep"
PROBES_DIR="${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_333_leq11_sweep"

mkdir -p "$RESULTS_DIR"
mkdir -p "$PROBES_DIR"
mkdir -p ${REPO}/claude_333_sweep/logs

if [ ! -d "$HF_MODELS" ]; then
    echo "ERROR: HF models directory not found: $HF_MODELS"
    echo "  Run 'python claude_333_sweep/push_to_hub.py' first."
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
    # yields the model name (not empty string). Critical — empty string would cause
    # all probe .pth files to collide as `_timestep_{N}.pth`.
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

    job_name="probe333_${model_name}"
    if echo "$IN_FLIGHT" | grep -Fxq "$job_name"; then
        echo "SKIP (in queue): $model_name"
        skipped_in_queue=$((skipped_in_queue + 1))
        continue
    fi

    echo "Submitting probe: $model_name"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=01:55:00
#SBATCH --export=ALL,MODEL_PATH=${model_dir}
#SBATCH --output=${REPO}/claude_333_sweep/logs/probe_${model_name}.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate


cd ${REPO}
python3 claude_333_sweep/claude_intermediate_states.py --model_path "\$MODEL_PATH"
EOF
    submitted=$((submitted + 1))
done

echo ""
echo "Summary:"
echo "  Submitted:           $submitted"
echo "  Skipped (exists):    $skipped_exists"
echo "  Skipped (in queue):  $skipped_in_queue"
echo "  Skipped (non-SFT):   $skipped_not_sft"
