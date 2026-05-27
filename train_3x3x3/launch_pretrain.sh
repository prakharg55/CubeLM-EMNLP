#!/bin/bash
# Launch 3x3x3 pretraining on full data (D1∪D2) for Figure 4.
# Pretraining is "free" — uses all data with random moves via CubePretrainDataset.
# 5 seeds (100-500), matching workshop paper.
# Trains until patience=10 convergence (num_epochs=100, effectively unlimited) with best-loss saving.
#
# Run from: ${REPO}/
# Usage: bash claude_333_fig4/launch_pretrain.sh

FULL_DATA="${DATA_ROOT}/3x3x3_data/claude_data333_complete_faces_train_3_150starts_uniform_split.csv"
CKPTS="${REPO}/ckpts"

mkdir -p ${REPO}/claude_333_fig4/logs

# Override which seeds to operate on:  SEEDS="100" bash claude_333_fig4/launch_pretrain.sh
SEEDS="${SEEDS:-100 200 300 400 500}"

# Snapshot queued job names to prevent double-submission when re-running the script.
QUEUED_JOBS=$(squeue -u "$USER" -h --format="%j" 2>/dev/null)

for seed in $SEEDS; do
    ckpt="${CKPTS}/pretrain_seed_${seed}_1024d_16L_16H.pt"
    if echo "$QUEUED_JOBS" | grep -q "^fig4pt_${seed}$"; then
        echo "SKIP (queued/running): pretrain seed=$seed"
        continue
    fi
    if [ -f "$ckpt" ]; then
        echo "SKIP (finished, ckpt exists): pretrain seed=$seed"
        continue
    fi

    echo "Submitting pretrain: seed=$seed (full data, until convergence)"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fig4pt_${seed}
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
#SBATCH --output=${REPO}/claude_333_fig4/logs/pretrain_${seed}.log

set -euo pipefail
source ${REPO}_env/bin/activate

export HF_HOME=${DATA_ROOT}/huggingface
export TRITON_HOME=/dev/shm
export UCX_HANDLE_ERRORS=none
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fig4/pretrain.py --cube_size 333 --seed $seed --d_model 1024 --n_layers 16 --n_heads 16 --wd 0.01 --lr 0.0001 --batch_size 128 --data_path $FULL_DATA
EOF
done

echo "All pretrain jobs submitted (5 seeds)."
