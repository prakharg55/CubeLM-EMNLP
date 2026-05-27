#!/bin/bash
# Launch 3x3x3 SFT jobs for Figure 4.
# 4 SFT variants × 5 seeds = 20 jobs:
#   - SFT(D1): SFT on first half only, no pretrain
#   - SFT(D1∪D2): SFT on full data, no pretrain
#   - PT+SFT(D1): Load pretrained weights, SFT on D1
#   - PT+SFT(D1∪D2): Load pretrained weights, SFT on full data
#
# Uses claude_333_fig4/train.py with patience=10, best-loss saving.
#
# Run from: ${REPO}/
# Usage: bash claude_333_fig4/launch_sft.sh
#
# NOTE: For PT+SFT variants, pretrain checkpoints must exist first.

D1="${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split_d1.csv"
D1D2="${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split.csv"
CKPTS="${REPO}/ckpts"
mkdir -p ${REPO}/claude_333_fig4/logs

# Override which seeds to operate on:  SEEDS="100" bash claude_333_fig4/launch_sft.sh
SEEDS="${SEEDS:-100 200 300 400 500}"

# Snapshot currently-queued job names so we can check if pretrain for a given seed is still running.
# Prevents PT+SFT from launching against a partially-written (best-loss mid-training) pretrain ckpt.
QUEUED_JOBS=$(squeue -u "$USER" -h --format="%j" 2>/dev/null)

for seed in $SEEDS; do
    pretrain_ckpt="${CKPTS}/pretrain_seed_${seed}_1024d_16L_16H.pt"
    # Match both fresh pretrain (fig4pt_<seed>) AND resume (fig4pt_<seed>_resume) — both write to the same .pt
    pretrain_still_running=$(echo "$QUEUED_JOBS" | grep -cE "^fig4pt_${seed}(_resume)?$" || true)

    # --- SFT(D1): SFT on first half, no pretrain ---
    suffix="_fig4_d1"
    ckpt="${CKPTS}/sft_seed_${seed}_1024d_16L_16H_datatype_full${suffix}.pt"
    if [ -f "$ckpt" ]; then
        echo "SKIP (exists): SFT(D1) seed=$seed"
    elif echo "$QUEUED_JOBS" | grep -q "^fig4sft_d1_${seed}$"; then
        echo "SKIP (already queued): SFT(D1) seed=$seed"
    else
        echo "Submitting SFT(D1): seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4sft_d1_${seed}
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
#SBATCH --output=${REPO}/claude_333_fig4/logs/sft_d1_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/train.py --cube_size 333 --lr 0.0001 --seed $seed --d_model 1024 --n_layers 16 --n_heads 16 --batch_size 128 --task sft --data_type full --data_path $D1 --exp_suffix $suffix
EOF
    fi

    # --- SFT(D1∪D2): SFT on full data, no pretrain ---
    suffix="_fig4_d1d2"
    ckpt="${CKPTS}/sft_seed_${seed}_1024d_16L_16H_datatype_full${suffix}.pt"
    if [ -f "$ckpt" ]; then
        echo "SKIP (exists): SFT(D1∪D2) seed=$seed"
    elif echo "$QUEUED_JOBS" | grep -q "^fig4sft_d1d2_${seed}$"; then
        echo "SKIP (already queued): SFT(D1∪D2) seed=$seed"
    else
        echo "Submitting SFT(D1∪D2): seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4sft_d1d2_${seed}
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
#SBATCH --output=${REPO}/claude_333_fig4/logs/sft_d1d2_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/train.py --cube_size 333 --lr 0.0001 --seed $seed --d_model 1024 --n_layers 16 --n_heads 16 --batch_size 128 --task sft --data_type full --data_path $D1D2 --exp_suffix $suffix
EOF
    fi

    # --- PT+SFT(D1): Pretrained, then SFT on D1 ---
    suffix="_fig4_d1"
    ckpt="${CKPTS}/sft_seed_${seed}_1024d_16L_16H_datatype_full_pretrain${suffix}.pt"
    if [ -f "$ckpt" ]; then
        echo "SKIP (exists): PT+SFT(D1) seed=$seed"
    elif [ ! -f "$pretrain_ckpt" ]; then
        echo "SKIP (pretrain not ready): PT+SFT(D1) seed=$seed"
    elif [ "$pretrain_still_running" != "0" ]; then
        echo "SKIP (pretrain job still queued/running — .pt is mid-training best-loss): PT+SFT(D1) seed=$seed"
    elif echo "$QUEUED_JOBS" | grep -q "^fig4ptsft_d1_${seed}$"; then
        echo "SKIP (already queued): PT+SFT(D1) seed=$seed"
    else
        echo "Submitting PT+SFT(D1): seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4ptsft_d1_${seed}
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
#SBATCH --output=${REPO}/claude_333_fig4/logs/sft_pretrain_d1_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/train.py --cube_size 333 --lr 0.0001 --seed $seed --d_model 1024 --n_layers 16 --n_heads 16 --batch_size 128 --task sft --data_type full --data_path $D1 --pretrain_path $pretrain_ckpt --exp_suffix $suffix
EOF
    fi

    # --- PT+SFT(D1∪D2): Pretrained, then SFT on full data ---
    suffix="_fig4_d1d2"
    ckpt="${CKPTS}/sft_seed_${seed}_1024d_16L_16H_datatype_full_pretrain${suffix}.pt"
    if [ -f "$ckpt" ]; then
        echo "SKIP (exists): PT+SFT(D1∪D2) seed=$seed"
    elif [ ! -f "$pretrain_ckpt" ]; then
        echo "SKIP (pretrain not ready): PT+SFT(D1∪D2) seed=$seed"
    elif [ "$pretrain_still_running" != "0" ]; then
        echo "SKIP (pretrain job still queued/running — .pt is mid-training best-loss): PT+SFT(D1∪D2) seed=$seed"
    elif echo "$QUEUED_JOBS" | grep -q "^fig4ptsft_d1d2_${seed}$"; then
        echo "SKIP (already queued): PT+SFT(D1∪D2) seed=$seed"
    else
        echo "Submitting PT+SFT(D1∪D2): seed=$seed"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4ptsft_d1d2_${seed}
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
#SBATCH --output=${REPO}/claude_333_fig4/logs/sft_pretrain_d1d2_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/train.py --cube_size 333 --lr 0.0001 --seed $seed --d_model 1024 --n_layers 16 --n_heads 16 --batch_size 128 --task sft --data_type full --data_path $D1D2 --pretrain_path $pretrain_ckpt --exp_suffix $suffix
EOF
    fi
done

echo "All SFT jobs submitted (up to 20 total: 4 variants × 5 seeds)."
