#!/bin/bash
# Launch 3x3x3 Joint training jobs for Figure 4.
# 2 variants × 5 seeds = 10 jobs:
#   - Joint(D1): Joint train on first half
#   - Joint(D1∪D2): Joint train on full data
#
# Run from: ${REPO}/
# Usage: bash claude_333_fig4/launch_joint.sh

D1="${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split_d1.csv"
D1D2="${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split.csv"
CKPTS="${REPO}/ckpts"
mkdir -p ${REPO}/claude_333_fig4/logs

# Override which seeds to operate on:  SEEDS="100" bash claude_333_fig4/launch_joint.sh
SEEDS="${SEEDS:-100 200 300 400 500}"

# Snapshot queued job names to prevent double-submission when re-running the script.
QUEUED_JOBS=$(squeue -u "$USER" -h --format="%j" 2>/dev/null)

for seed in $SEEDS; do

    # --- Joint(D1) ---
    suffix="_fig4_d1"
    ckpt="${CKPTS}/joint_seed_${seed}_1024d_16L_16H_datatype_full_alpha_1.0${suffix}.pt"
    if echo "$QUEUED_JOBS" | grep -q "^fig4jnt_d1_${seed}$"; then
        echo "SKIP (already queued): Joint(D1) seed=$seed"
    elif [ -f "$ckpt" ]; then
        echo "SKIP (exists): Joint(D1) seed=$seed"
    else
        echo "Submitting Joint(D1): seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4jnt_d1_${seed}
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
#SBATCH --output=${REPO}/claude_333_fig4/logs/joint_d1_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/train.py --cube_size 333 --lr 0.0001 --seed $seed --d_model 1024 --n_layers 16 --n_heads 16 --batch_size 128 --task joint --alpha 1.0 --data_type full --data_path $D1 --exp_suffix $suffix
EOF
    fi

    # --- Joint(D1∪D2) ---
    suffix="_fig4_d1d2"
    ckpt="${CKPTS}/joint_seed_${seed}_1024d_16L_16H_datatype_full_alpha_1.0${suffix}.pt"
    if echo "$QUEUED_JOBS" | grep -q "^fig4jnt_d1d2_${seed}$"; then
        echo "SKIP (already queued): Joint(D1∪D2) seed=$seed"
    elif [ -f "$ckpt" ]; then
        echo "SKIP (exists): Joint(D1∪D2) seed=$seed"
    else
        echo "Submitting Joint(D1∪D2): seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4jnt_d1d2_${seed}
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
#SBATCH --output=${REPO}/claude_333_fig4/logs/joint_d1d2_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/train.py --cube_size 333 --lr 0.0001 --seed $seed --d_model 1024 --n_layers 16 --n_heads 16 --batch_size 128 --task joint --alpha 1.0 --data_type full --data_path $D1D2 --exp_suffix $suffix
EOF
    fi
done

echo "All Joint jobs submitted (up to 10 total: 2 variants × 5 seeds)."
