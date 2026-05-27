#!/bin/bash
# Launch probing jobs on 3x3x3 leq11 fixed_sft SFT models.
#
# Mirrors claude_222_fixed_sft/launch_probes.sh, with <cluster> cluster directives.
# Filters to SFT models only (skips pretrain and grpo).
# SFT model name pattern:
#   - sft_fxsft_r0of8_epoch3                       (no pretrain)
#   - sft_fxsft_r{k}of8_pt{N}ep_epoch3 for k=1..8  (with pretrain, PT epochs N=1..5)
# Total: 1 + 8×5 = 41 SFT models.

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_333/fixed_sft"
RESULTS_DIR="${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_leq11_fixed_sft"
PROBES_DIR="${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_333_leq11_fixed_sft"

mkdir -p "$RESULTS_DIR"
mkdir -p "$PROBES_DIR"
mkdir -p ${REPO}/claude_333_fixed_sft/logs

if [ ! -d "$HF_MODELS" ]; then
    echo "ERROR: HF models directory not found: $HF_MODELS"
    exit 1
fi

submitted=0
skipped_exists=0
skipped_not_sft=0
skipped_in_queue=0

IN_FLIGHT=$(squeue -u "$USER" -h -o "%j" 2>/dev/null)

for model_dir in "$HF_MODELS"/*/; do
    model_dir="${model_dir%/}"
    model_name=$(basename "$model_dir")

    if [[ ! "$model_name" =~ ^sft_fxsft_r[0-8]of8(_pt[1-5]ep)?_epoch3$ ]]; then
        skipped_not_sft=$((skipped_not_sft + 1))
        continue
    fi

    result_file="${RESULTS_DIR}/${model_name}.json"
    if [ -f "$result_file" ]; then
        echo "SKIP (results exist): $model_name"
        skipped_exists=$((skipped_exists + 1))
        continue
    fi

    job_name="probe333fx_${model_name}"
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
#SBATCH --output=${REPO}/claude_333_fixed_sft/logs/probe_${model_name}.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate


cd ${REPO}
python3 claude_333_fixed_sft/claude_intermediate_states.py --model_path "\$MODEL_PATH"
EOF
    submitted=$((submitted + 1))
done

echo ""
echo "Summary:"
echo "  Submitted:           $submitted"
echo "  Skipped (exists):    $skipped_exists"
echo "  Skipped (in queue):  $skipped_in_queue"
echo "  Skipped (non-SFT):   $skipped_not_sft"
