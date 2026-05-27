#!/bin/bash
# Run inference on 2x2x2 SWEEP models ONLY, in a SINGLE job.
# All remaining models are processed sequentially inside one sbatch allocation
# (instead of one sbatch per model). Pre-validates all expected models exist
# before submitting.
#
# Run from: ${REPO}/
# Usage: bash claude_222_sweep/launch_inference_serial.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_222/models_v2"
OUTPUT_DIR="${REPO}/claude_222_sweep/inference_results"

mkdir -p "$OUTPUT_DIR"
mkdir -p ${REPO}/claude_222_sweep/logs

# --- Pre-validation: check all expected models exist ---
echo "=== Pre-validation ==="
missing=0
expected=0

# SFT models: 0/8 epoch1-5, 1/8-7/8 epoch1-5
for k in 0 1 2 3 4 5 6 7; do
    for N in 1 2 3 4 5; do
        expected=$((expected+1))
        model_dir="${HF_MODELS}/sft_r${k}of8_epoch${N}"
        if [ ! -f "${model_dir}/config.json" ] || { [ ! -f "${model_dir}/model.safetensors" ] && [ ! -f "${model_dir}/pytorch_model.bin" ]; }; then
            echo "MISSING SFT: sft_r${k}of8_epoch${N}"
            missing=$((missing+1))
        fi
    done
done

# GRPO models: same set but with grpo_ prefix
for k in 0 1 2 3 4 5 6 7; do
    for N in 1 2 3 4 5; do
        expected=$((expected+1))
        model_dir="${HF_MODELS}/grpo_sft_r${k}of8_epoch${N}_grpo"
        if [ ! -f "${model_dir}/config.json" ] || { [ ! -f "${model_dir}/model.safetensors" ] && [ ! -f "${model_dir}/pytorch_model.bin" ]; }; then
            echo "MISSING GRPO: grpo_sft_r${k}of8_epoch${N}_grpo"
            missing=$((missing+1))
        fi
    done
done

echo "Expected: $expected models, Missing: $missing"

if [ $missing -gt 0 ]; then
    echo ""
    echo "ERROR: $missing models are missing. Run push_to_hub.py first or check GRPO completion."
    echo "Aborting — no jobs submitted."
    exit 1
fi

echo "All $expected models validated. Building model list..."
echo ""

# --- Collect remaining models (those without results) ---
remaining=()
for model_dir in "$HF_MODELS"/sft_r*of8_epoch* "$HF_MODELS"/grpo_sft_r*of8_epoch*_grpo; do
    [ ! -d "$model_dir" ] && continue
    model_name=$(basename "$model_dir")

    result_file="${OUTPUT_DIR}/${model_name}_test_accuracy.csv"
    if [ -f "$result_file" ]; then
        echo "SKIP (results exist): $model_name"
        continue
    fi

    remaining+=("$model_dir")
done

count=${#remaining[@]}
if [ $count -eq 0 ]; then
    echo "Nothing to do — all inference results exist."
    exit 0
fi

echo ""
echo "Submitting 1 job that will run $count models sequentially."

# Embed model list into the sbatch script via a heredoc-safe newline-separated string
MODEL_LIST=$(printf "%s\n" "${remaining[@]}")

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=inf_serial_222sweep
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=00:59:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_sweep/logs/inference_serial.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH

while IFS= read -r model_dir; do
    [ -z "\$model_dir" ] && continue
    model_name=\$(basename "\$model_dir")
    per_model_log="${REPO}/claude_222_sweep/logs/inference_\${model_name}.log"

    echo "=============================================="
    echo "[\$(date)] Running inference: \$model_name"
    echo "=============================================="
    python3 claude_222_sweep/claude_inference.py --model_path "\$model_dir" --cube_size 222 --output_dir $OUTPUT_DIR 2>&1 | tee "\$per_model_log"
done <<'MODELS'
${MODEL_LIST}
MODELS

echo "=============================================="
echo "[\$(date)] All inference runs complete."
EOF

echo "Submitted serial inference job."
