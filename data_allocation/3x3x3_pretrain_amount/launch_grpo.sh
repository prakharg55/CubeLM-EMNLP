#!/bin/bash
# Launch GRPO jobs for the 3x3x3 "fixed SFT, varying pretrain" experiment on <institution> <cluster>.
# 41 jobs: 1 (0/8) + 8 fractions × 5 pretrain epochs = 41, each 1 epoch GRPO.
#
# All jobs use seed 42.
# Requires HF-format SFT models at HF_MODELS (transferred from <cluster> via Globus).
#
# Run from: ${REPO}/
# Usage: bash claude_333_fixed_sft/launch_grpo.sh

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_333/fixed_sft"
GRPO_CKPTS="${DATA_ROOT}/cubeLM/ckpts/grpo"
GRPO_DATA="${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11_fxsft_grpo.csv"
SEED=42
SFT_EPOCHS=3

mkdir -p ${REPO}/claude_333_fixed_sft/logs
mkdir -p "$GRPO_CKPTS"

# Snapshot running/pending job names to avoid duplicate submissions
QUEUED_JOBS=$(squeue -u "$USER" -h --format="%j" 2>/dev/null)

# 0/8: No pretrain
model_path="${HF_MODELS}/sft_fxsft_r0of8_epoch${SFT_EPOCHS}"
out_name="sft_fxsft_r0of8_epoch${SFT_EPOCHS}_grpo"

if [ ! -d "$model_path" ]; then
    echo "SKIP (HF model not found): $model_path"
elif [ -f "${GRPO_CKPTS}/${out_name}/config.json" ] || [ -f "${HF_MODELS}/grpo_${out_name}/config.json" ]; then
    echo "SKIP (GRPO already done): $out_name"
elif echo "$QUEUED_JOBS" | grep -q "^fx333grpo_r0of8$"; then
    echo "SKIP (already queued): fx333grpo_r0of8"
else
    echo "Submitting GRPO: no pretrain (0/8)"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fx333grpo_r0of8
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=17:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fixed_sft/logs/grpo_r0of8.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fixed_sft/grpo_train.py --seed $SEED --model_name $model_path --train_data_file $GRPO_DATA
EOF
fi

# 1/8 through 8/8 × 5 pretrain epochs
for k_num in 1 2 3 4 5 6 7 8; do
    for N in 1 2 3 4 5; do
        model_path="${HF_MODELS}/sft_fxsft_r${k_num}of8_pt${N}ep_epoch${SFT_EPOCHS}"
        out_name="sft_fxsft_r${k_num}of8_pt${N}ep_epoch${SFT_EPOCHS}_grpo"

        if [ ! -d "$model_path" ]; then
            echo "SKIP (HF model not found): $model_path"
            continue
        fi

        if [ -f "${GRPO_CKPTS}/${out_name}/config.json" ] || [ -f "${HF_MODELS}/grpo_${out_name}/config.json" ]; then
            echo "SKIP (GRPO already done): $out_name"
            continue
        fi

        job_name="fx333grpo_r${k_num}of8_pt${N}"
        if echo "$QUEUED_JOBS" | grep -q "^${job_name}$"; then
            echo "SKIP (already queued): $job_name"
            continue
        fi

        echo "Submitting GRPO: pretrain ${k_num}/8 epoch ${N}"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fx333grpo_r${k_num}of8_pt${N}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=17:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fixed_sft/logs/grpo_r${k_num}of8_pt${N}ep.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fixed_sft/grpo_train.py --seed $SEED --model_name $model_path --train_data_file $GRPO_DATA
EOF
    done
done

echo "All GRPO jobs submitted (41 total)."
