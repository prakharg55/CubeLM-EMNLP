#!/bin/bash
# Run inference on 3x3x3 SWEEP models ONLY.
# Pre-validates all expected models exist before submitting any jobs.
#
# Run from: ${REPO}/
# Usage: bash claude_333_sweep/launch_inference.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_333/leq11_sweep"
OUTPUT_DIR="${REPO}/claude_333_sweep/inference_results"

mkdir -p "$OUTPUT_DIR"
mkdir -p ${REPO}/claude_333_sweep/logs

# --- Pre-validation ---
echo "=== Pre-validation ==="
missing=0
expected=0

for k in 0 1 2 3 4 5 6 7; do
    for N in 1 2 3 4 5; do
        expected=$((expected+1))
        if [ ! -f "${HF_MODELS}/sft_r${k}of8_epoch${N}/config.json" ] || { [ ! -f "${HF_MODELS}/sft_r${k}of8_epoch${N}/model.safetensors" ] && [ ! -f "${HF_MODELS}/sft_r${k}of8_epoch${N}/pytorch_model.bin" ]; }; then
            echo "MISSING SFT: sft_r${k}of8_epoch${N}"
            missing=$((missing+1))
        fi
    done
done

for k in 0 1 2 3 4 5 6 7; do
    for N in 1 2 3 4 5; do
        expected=$((expected+1))
        if [ ! -f "${HF_MODELS}/grpo_sft_r${k}of8_epoch${N}_grpo/config.json" ] || { [ ! -f "${HF_MODELS}/grpo_sft_r${k}of8_epoch${N}_grpo/model.safetensors" ] && [ ! -f "${HF_MODELS}/grpo_sft_r${k}of8_epoch${N}_grpo/pytorch_model.bin" ]; }; then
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

echo "All $expected models validated. Submitting inference jobs..."
echo ""

# --- Submit jobs ---
count=0
for model_dir in "$HF_MODELS"/sft_r*of8_epoch* "$HF_MODELS"/grpo_sft_r*of8_epoch*_grpo; do
    [ ! -d "$model_dir" ] && continue
    model_name=$(basename "$model_dir")

    result_file="${OUTPUT_DIR}/${model_name}_test_accuracy.csv"
    if [ -f "$result_file" ]; then
        echo "SKIP (results exist): $model_name"
        continue
    fi

    count=$((count+1))
    echo "Submitting inference: $model_name"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=inf333_${model_name}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=00:15:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_sweep/logs/inference_${model_name}.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_sweep/claude_inference.py --model_path ${model_dir} --cube_size 333 --output_dir $OUTPUT_DIR
EOF
done

echo "Submitted $count inference jobs."
