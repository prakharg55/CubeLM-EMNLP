#!/bin/bash
# Launch all 3x3x3 leq11 pretrain jobs for the sweep.
# 8 pretrain jobs: ratios 1/8 through 7/8 + 8/8 (pretrain-only on full D1).
# 0/8 has no pretrain step.
#
# All jobs use the same seed (42) for controlled comparison.
#
# Run from: ${REPO}/
# Usage: bash claude_333_sweep/launch_pretrain.sh

DATA_BASE="${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11_split_sft"
CKPTS="${REPO}/ckpts"
SEED=42
NUM_EPOCHS=5

mkdir -p ${REPO}/claude_333_sweep/logs

# Ratios 1/8 through 7/8
for k_num in 1 2 3 4 5 6 7; do
    suffix="_r${k_num}of8"
    data_path="${DATA_BASE}_${k_num}of8_pt1.csv"

    if [ ! -f "$data_path" ]; then
        echo "ERROR: Data file not found: $data_path"
        echo "  Run 'python claude_333_sweep/generate_splits.py' first."
        exit 1
    fi

    ckpt="${CKPTS}/pretrain_seed_${SEED}_1024d_16L_16H${suffix}_epoch${NUM_EPOCHS}.pt"
    if [ -f "$ckpt" ]; then
        echo "SKIP (checkpoint exists): $ckpt"
        continue
    fi

    echo "Submitting pretrain: ratio=${k_num}/8, ${NUM_EPOCHS} epochs"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=pt333_r${k_num}of8
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=04:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_sweep/logs/pretrain_r${k_num}of8.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_sweep/pretrain.py --cube_size 333 --seed $SEED --d_model 1024 --n_layers 16 --n_heads 16 --wd 0.01 --lr 0.0001 --batch_size 128 --data_path $data_path --num_epochs $NUM_EPOCHS --exp_suffix $suffix
EOF
done

# 8/8 = 100% pretrain (uses full D1 file)
suffix="_r8of8"
data_path="${DATA_BASE}.csv"
ckpt="${CKPTS}/pretrain_seed_${SEED}_1024d_16L_16H${suffix}_epoch${NUM_EPOCHS}.pt"
if [ -f "$ckpt" ]; then
    echo "SKIP (checkpoint exists): $ckpt"
else
    echo "Submitting pretrain: ratio=8/8 (pretrain-only, full D1), ${NUM_EPOCHS} epochs"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=pt333_r8of8
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=04:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_sweep/logs/pretrain_r8of8.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_sweep/pretrain.py --cube_size 333 --seed $SEED --d_model 1024 --n_layers 16 --n_heads 16 --wd 0.01 --lr 0.0001 --batch_size 128 --data_path $data_path --num_epochs $NUM_EPOCHS --exp_suffix $suffix
EOF
fi

echo "All pretrain jobs submitted (8 total, ${NUM_EPOCHS} epochs each)."
