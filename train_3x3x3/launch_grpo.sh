#!/bin/bash
# Launch 3x3x3 GRPO jobs for Figure 4.
# GRPO is applied to D1-trained models only: SFT(D1), PT+SFT(D1), Joint(D1).
# 3 variants × 5 seeds = 15 jobs, 3 epochs each (matching workshop paper).
#
# Requires HF-format models (run push_to_hub.py first).
#
# Run from: ${REPO}/
# Usage: bash claude_333_fig4/launch_grpo.sh

HF_MODELS="${DATA_ROOT}/hf_models/models_333/fig4"
GRPO_CKPTS="${REPO}/ckpts/grpo"
GRPO_DATA="${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split_d2.csv"

mkdir -p ${REPO}/claude_333_fig4/logs

# Override which seeds to operate on:  SEEDS="100" bash claude_333_fig4/launch_grpo.sh
SEEDS="${SEEDS:-100 200 300 400 500}"

# Snapshot running/pending job names to avoid duplicate submissions
QUEUED_JOBS=$(squeue -u "$USER" -h --format="%j" 2>/dev/null)

for seed in $SEEDS; do

    # --- SFT(D1) + GRPO(D2) ---
    model_path="${HF_MODELS}/sft_seed_${seed}_fig4_d1"
    out_name="sft_seed_${seed}_fig4_d1_grpo"
    if [ ! -d "$model_path" ]; then
        echo "SKIP (HF model not found): $model_path"
    elif [ -f "${GRPO_CKPTS}/${out_name}/config.json" ]; then
        echo "SKIP (GRPO already done): $out_name"
    elif echo "$QUEUED_JOBS" | grep -q "^fig4grpo_sft_${seed}$"; then
        echo "SKIP (already queued): fig4grpo_sft_${seed}"
    else
        echo "Submitting GRPO: SFT(D1) seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4grpo_sft_${seed}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=72
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --time=11:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fig4/logs/grpo_sft_d1_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/grpo_train.py --seed $seed --model_name $model_path --train_data_file $GRPO_DATA
EOF
    fi

    # --- PT+SFT(D1) + GRPO(D2) ---
    model_path="${HF_MODELS}/sft_seed_${seed}_pretrain_fig4_d1"
    out_name="sft_seed_${seed}_pretrain_fig4_d1_grpo"
    if [ ! -d "$model_path" ]; then
        echo "SKIP (HF model not found): $model_path"
    elif [ -f "${GRPO_CKPTS}/${out_name}/config.json" ]; then
        echo "SKIP (GRPO already done): $out_name"
    elif echo "$QUEUED_JOBS" | grep -q "^fig4grpo_ptsft_${seed}$"; then
        echo "SKIP (already queued): fig4grpo_ptsft_${seed}"
    else
        echo "Submitting GRPO: PT+SFT(D1) seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4grpo_ptsft_${seed}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=72
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --time=11:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fig4/logs/grpo_ptsft_d1_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/grpo_train.py --seed $seed --model_name $model_path --train_data_file $GRPO_DATA
EOF
    fi

    # --- Joint(D1) + GRPO(D2) ---
    model_path="${HF_MODELS}/joint_seed_${seed}_fig4_d1"
    out_name="joint_seed_${seed}_fig4_d1_grpo"
    if [ ! -d "$model_path" ]; then
        echo "SKIP (HF model not found): $model_path"
    elif [ -f "${GRPO_CKPTS}/${out_name}/config.json" ]; then
        echo "SKIP (GRPO already done): $out_name"
    elif echo "$QUEUED_JOBS" | grep -q "^fig4grpo_jnt_${seed}$"; then
        echo "SKIP (already queued): fig4grpo_jnt_${seed}"
    else
        echo "Submitting GRPO: Joint(D1) seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4grpo_jnt_${seed}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=72
#SBATCH --uenv=pytorch/v2.9.1:v2
#SBATCH --view=default
#SBATCH --time=11:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fig4/logs/grpo_joint_d1_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/grpo_train.py --seed $seed --model_name $model_path --train_data_file $GRPO_DATA
EOF
    fi
done

echo "All GRPO jobs submitted (up to 15 total: 3 variants × 5 seeds)."
