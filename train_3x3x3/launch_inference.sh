#!/bin/bash
# Run inference on 3x3x3 FIGURE 4 models ONLY.
# Pre-validates all expected models exist before submitting any jobs.
#
# Run from: ${REPO}/
# Usage: bash claude_333_fig4/launch_inference.sh

HF_MODELS="${DATA_ROOT}/hf_models/models_333/fig4"
OUTPUT_DIR="${REPO}/claude_333_fig4/inference_results"

mkdir -p "$OUTPUT_DIR"
mkdir -p ${REPO}/claude_333_fig4/logs

# Override which seeds to operate on:  SEEDS="100" bash claude_333_fig4/launch_inference.sh
SEEDS="${SEEDS:-100 200 300 400 500}"

# --- Pre-validation ---
echo "=== Pre-validation ==="
missing=0
expected=0

for seed in $SEEDS; do
    # SFT models: 4 variants per seed
    for variant in "sft_seed_${seed}_fig4_d1" "sft_seed_${seed}_fig4_d1d2" "sft_seed_${seed}_pretrain_fig4_d1" "sft_seed_${seed}_pretrain_fig4_d1d2"; do
        expected=$((expected+1))
        if [ ! -f "${HF_MODELS}/${variant}/config.json" ] || { [ ! -f "${HF_MODELS}/${variant}/model.safetensors" ] && [ ! -f "${HF_MODELS}/${variant}/pytorch_model.bin" ]; }; then
            echo "MISSING: ${variant}"
            missing=$((missing+1))
        fi
    done

    # Joint models: 2 variants per seed
    for variant in "joint_seed_${seed}_fig4_d1" "joint_seed_${seed}_fig4_d1d2"; do
        expected=$((expected+1))
        if [ ! -f "${HF_MODELS}/${variant}/config.json" ] || { [ ! -f "${HF_MODELS}/${variant}/model.safetensors" ] && [ ! -f "${HF_MODELS}/${variant}/pytorch_model.bin" ]; }; then
            echo "MISSING: ${variant}"
            missing=$((missing+1))
        fi
    done

    # GRPO models: 3 variants per seed (D1 models only)
    for variant in "grpo_sft_seed_${seed}_fig4_d1_grpo" "grpo_sft_seed_${seed}_pretrain_fig4_d1_grpo" "grpo_joint_seed_${seed}_fig4_d1_grpo"; do
        expected=$((expected+1))
        if [ ! -f "${HF_MODELS}/${variant}/config.json" ] || { [ ! -f "${HF_MODELS}/${variant}/model.safetensors" ] && [ ! -f "${HF_MODELS}/${variant}/pytorch_model.bin" ]; }; then
            echo "MISSING: ${variant}"
            missing=$((missing+1))
        fi
    done
done

echo "Expected: $expected models, Missing: $missing"

if [ $missing -gt 0 ]; then
    echo ""
    echo "ERROR: $missing models are missing. Run push_to_hub.py first or check training/GRPO completion."
    echo "Aborting — no jobs submitted."
    exit 1
fi

echo "All $expected models validated. Submitting inference jobs..."
echo ""

# Snapshot queued job names to prevent double-submission on re-run.
QUEUED_JOBS=$(squeue -u "$USER" -h --format="%j" 2>/dev/null)

# --- Submit jobs ---
count=0
for model_dir in "$HF_MODELS"/sft_seed_* "$HF_MODELS"/joint_seed_* "$HF_MODELS"/grpo_sft_seed_* "$HF_MODELS"/grpo_joint_seed_*; do
    [ ! -d "$model_dir" ] && continue
    model_name=$(basename "$model_dir")

    # Skip pretrain-only
    [[ "$model_name" == pretrain_* ]] && continue
    # Skip dr_grpo duplicates
    [[ "$model_name" == grpo_dr_grpo_* ]] && continue

    # Filter by SEEDS — extract the seed from the model dir name (e.g. sft_seed_100_fig4_d1 -> 100)
    seed_match=$(echo "$model_name" | grep -oE "_seed_[0-9]+_" | head -1 | tr -d '_' | sed 's/seed//')
    if ! echo " $SEEDS " | grep -q " ${seed_match} "; then
        continue
    fi

    result_file="${OUTPUT_DIR}/${model_name}_test_accuracy.csv"
    if echo "$QUEUED_JOBS" | grep -q "^fig4inf_${model_name}$"; then
        echo "SKIP (already queued): $model_name"
        continue
    fi
    if [ -f "$result_file" ]; then
        echo "SKIP (results exist): $model_name"
        continue
    fi

    count=$((count+1))
    echo "Submitting inference: $model_name"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4inf_${model_name}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=FAIL
#SBATCH # --account=<your-account>
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=72
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --time=00:45:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fig4/logs/inference_${model_name}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/claude_inference.py --model_path ${model_dir} --cube_size 333 --output_dir $OUTPUT_DIR
EOF
done

echo "Submitted $count inference jobs."
