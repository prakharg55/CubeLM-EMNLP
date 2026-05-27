#!/bin/bash
# Run inference on 2x2x2 FIXED_SFT models ONLY, in a SINGLE job.
# All remaining models are processed sequentially inside one sbatch allocation
# (instead of one sbatch per model). Pre-validates all expected models exist
# before submitting.
#
# Run from: ${REPO}/
# Usage: bash claude_222_fixed_sft/launch_inference_serial.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_222/fixed_sft"
OUTPUT_DIR="${REPO}/claude_222_fixed_sft/inference_results"
SFT_EPOCHS=3

mkdir -p "$OUTPUT_DIR"
mkdir -p ${REPO}/claude_222_fixed_sft/logs

# --- Pre-validation ---
echo "=== Pre-validation ==="
missing=0
expected=0

# 0/8: 1 SFT model
expected=$((expected+1))
if [ ! -f "${HF_MODELS}/sft_fxsft_r0of8_epoch${SFT_EPOCHS}/config.json" ] || { [ ! -f "${HF_MODELS}/sft_fxsft_r0of8_epoch${SFT_EPOCHS}/model.safetensors" ] && [ ! -f "${HF_MODELS}/sft_fxsft_r0of8_epoch${SFT_EPOCHS}/pytorch_model.bin" ]; }; then
    echo "MISSING SFT: sft_fxsft_r0of8_epoch${SFT_EPOCHS}"
    missing=$((missing+1))
fi

# 1/8-8/8: 5 PT epochs each
for k in 1 2 3 4 5 6 7 8; do
    for N in 1 2 3 4 5; do
        expected=$((expected+1))
        if [ ! -f "${HF_MODELS}/sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}/config.json" ] || { [ ! -f "${HF_MODELS}/sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}/model.safetensors" ] && [ ! -f "${HF_MODELS}/sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}/pytorch_model.bin" ]; }; then
            echo "MISSING SFT: sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}"
            missing=$((missing+1))
        fi
    done
done

# GRPO: same set
expected=$((expected+1))
if [ ! -f "${HF_MODELS}/grpo_sft_fxsft_r0of8_epoch${SFT_EPOCHS}_grpo/config.json" ] || { [ ! -f "${HF_MODELS}/grpo_sft_fxsft_r0of8_epoch${SFT_EPOCHS}_grpo/model.safetensors" ] && [ ! -f "${HF_MODELS}/grpo_sft_fxsft_r0of8_epoch${SFT_EPOCHS}_grpo/pytorch_model.bin" ]; }; then
    echo "MISSING GRPO: grpo_sft_fxsft_r0of8_epoch${SFT_EPOCHS}_grpo"
    missing=$((missing+1))
fi

for k in 1 2 3 4 5 6 7 8; do
    for N in 1 2 3 4 5; do
        expected=$((expected+1))
        if [ ! -f "${HF_MODELS}/grpo_sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}_grpo/config.json" ] || { [ ! -f "${HF_MODELS}/grpo_sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}_grpo/model.safetensors" ] && [ ! -f "${HF_MODELS}/grpo_sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}_grpo/pytorch_model.bin" ]; }; then
            echo "MISSING GRPO: grpo_sft_fxsft_r${k}of8_pt${N}ep_epoch${SFT_EPOCHS}_grpo"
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
for model_dir in "$HF_MODELS"/sft_fxsft_* "$HF_MODELS"/grpo_sft_fxsft_*; do
    [ ! -d "$model_dir" ] && continue
    model_name=$(basename "$model_dir")

    # Skip dr_grpo duplicates
    [[ "$model_name" == grpo_dr_grpo_* ]] && continue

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

MODEL_LIST=$(printf "%s\n" "${remaining[@]}")

sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fxinf_serial_222
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=00:59:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_fixed_sft/logs/inference_serial.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH

while IFS= read -r model_dir; do
    [ -z "\$model_dir" ] && continue
    model_name=\$(basename "\$model_dir")
    per_model_log="${REPO}/claude_222_fixed_sft/logs/inference_\${model_name}.log"

    echo "=============================================="
    echo "[\$(date)] Running inference: \$model_name"
    echo "=============================================="
    python3 claude_222_fixed_sft/claude_inference.py --model_path "\$model_dir" --cube_size 222 --output_dir $OUTPUT_DIR 2>&1 | tee "\$per_model_log"
done <<'MODELS'
${MODEL_LIST}
MODELS

echo "=============================================="
echo "[\$(date)] All inference runs complete."
EOF

echo "Submitted serial inference job."
