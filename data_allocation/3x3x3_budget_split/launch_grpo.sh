#!/bin/bash
# Launch all 3x3x3 leq11 GRPO jobs for the sweep.
# 40 jobs total: 8 ratios × 5 epoch configs, each 1 epoch of GRPO on D2.
# 8/8 (pretrain-only) is skipped.
#
# All jobs use the same seed (42).
# Requires HF-format models (run push_to_hub.py first).
#
# Run from: ${REPO}/
# Usage: bash claude_333_sweep/launch_grpo.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_333/leq11_sweep"
GRPO_CKPTS="${REPO}/ckpts/grpo"
GRPO_DATA="${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11_split_grpo.csv"
SEED=42

mkdir -p ${REPO}/claude_333_sweep/logs

# Snapshot running/pending job names to avoid duplicate submissions
QUEUED_JOBS=$(squeue -u "$USER" -h --format="%j" 2>/dev/null)

for N in 1 2 3 4 5; do

    # 0/8: SFT-only model
    model_path="${HF_MODELS}/sft_r0of8_epoch${N}"
    out_name="sft_r0of8_epoch${N}_grpo"

    if [ ! -d "$model_path" ]; then
        echo "SKIP (HF model not found): $model_path"
    elif [ -f "${GRPO_CKPTS}/${out_name}/config.json" ] || [ -f "${HF_MODELS}/grpo_${out_name}/config.json" ]; then
        echo "SKIP (GRPO already done): $out_name"
    elif echo "$QUEUED_JOBS" | grep -q "^grpo333_r0of8_${N}e$"; then
        echo "SKIP (already queued): grpo333_r0of8_${N}e"
    else
        echo "Submitting GRPO: ${N}ep (0/8 SFT-only)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=grpo333_r0of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=9:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_sweep/logs/grpo_r0of8_${N}ep.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_sweep/grpo_train.py --seed $SEED --model_name $model_path --train_data_file $GRPO_DATA
EOF
    fi

    # 1/8 through 7/8: PreTrain+SFT models
    for k_num in 1 2 3 4 5 6 7; do
        model_path="${HF_MODELS}/sft_r${k_num}of8_epoch${N}"
        out_name="sft_r${k_num}of8_epoch${N}_grpo"

        if [ ! -d "$model_path" ]; then
            echo "SKIP (HF model not found): $model_path"
            continue
        fi

        if [ -f "${GRPO_CKPTS}/${out_name}/config.json" ] || [ -f "${HF_MODELS}/grpo_${out_name}/config.json" ]; then
            echo "SKIP (GRPO already done): $out_name"
            continue
        fi

        job_name="grpo333_r${k_num}of8_${N}e"
        if echo "$QUEUED_JOBS" | grep -q "^${job_name}$"; then
            echo "SKIP (already queued): $job_name"
            continue
        fi

        echo "Submitting GRPO: ${N}ep (${k_num}/8 pretrain+SFT)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=grpo333_r${k_num}of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=9:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_sweep/logs/grpo_r${k_num}of8_${N}ep.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_sweep/grpo_train.py --seed $SEED --model_name $model_path --train_data_file $GRPO_DATA
EOF
    done
done

echo "All GRPO jobs submitted (40 total)."
