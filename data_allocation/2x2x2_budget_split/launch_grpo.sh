#!/bin/bash
# Launch all 2x2x2 GRPO jobs for the <cluster> sweep.
# 40 jobs total: 8 ratios × 5 epoch configs, each 1 epoch of GRPO on D2.
# 8/8 (pretrain-only) is skipped — no SFT model to post-train.
#
# All jobs use the same seed (42).
# Requires HF-format models (run push_to_hub.py first).
#
# Run from: ${REPO}/
# Usage: bash claude_222_sweep/launch_grpo.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_222/models_v2"
GRPO_CKPTS="${DATA_ROOT}/cubeLM/ckpts/grpo"
GRPO_DATA="${DATA_ROOT}/gpt2/data222_complete_faces_threshold_2_train_2starts_new_split_grpo.csv"
SEED=42

mkdir -p ${REPO}/claude_222_sweep/logs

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
    elif echo "$QUEUED_JOBS" | grep -q "^grpo_r0of8_${N}e$"; then
        echo "SKIP (already queued): grpo_r0of8_${N}e"
    else
        echo "Submitting GRPO: ${N}ep (0/8 SFT-only)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=grpo_r0of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=14:00:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_sweep/logs/grpo_r0of8_${N}ep.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_sweep/grpo_train.py --seed $SEED --model_name $model_path --train_data_file $GRPO_DATA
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

        job_name="grpo_r${k_num}of8_${N}e"
        if echo "$QUEUED_JOBS" | grep -q "^${job_name}$"; then
            echo "SKIP (already queued): $job_name"
            continue
        fi

        echo "Submitting GRPO: ${N}ep (${k_num}/8 pretrain+SFT)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=grpo_r${k_num}of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=14:00:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_sweep/logs/grpo_r${k_num}of8_${N}ep.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_sweep/grpo_train.py --seed $SEED --model_name $model_path --train_data_file $GRPO_DATA
EOF
    done
done

echo "All GRPO jobs submitted (40 total)."
