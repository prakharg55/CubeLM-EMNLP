#!/bin/bash
# Launch all 2x2x2 pretrain jobs for the <cluster> sweep.
# 8 pretrain jobs: ratios 1/8 through 7/8 + 8/8 (pretrain-only on full D1).
# 0/8 has no pretrain step.
#
# All jobs use the same seed (42) for controlled comparison.
# Ratio is encoded in --exp_suffix to avoid filename collisions.
#
# Run from: ${REPO}/
# Usage: bash claude_222_sweep/launch_pretrain.sh

DATA_BASE="${DATA_ROOT}/gpt2/data222_complete_faces_threshold_2_train_2starts_new_split_sft"
CKPTS="${DATA_ROOT}/cubeLM/ckpts"
SEED=42
NUM_EPOCHS=5

mkdir -p ${REPO}/claude_222_sweep/logs

# Ratios 1/8 through 7/8 use split pt1 data for pretrain
for k_num in 1 2 3 4 5 6 7; do
    suffix="_r${k_num}of8"
    data_path="${DATA_BASE}_${k_num}of8_pt1.csv"

    if [ ! -f "$data_path" ]; then
        echo "ERROR: Data file not found: $data_path"
        echo "  Run 'python claude_222_sweep/generate_splits.py' first."
        exit 1
    fi

    ckpt="${CKPTS}/pretrain_seed_${SEED}_512d_8L_8H${suffix}_epoch${NUM_EPOCHS}.pt"
    if [ -f "$ckpt" ]; then
        echo "SKIP (checkpoint exists): $ckpt"
        continue
    fi

    echo "Submitting pretrain: ratio=${k_num}/8, ${NUM_EPOCHS} epochs"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=pt_r${k_num}of8
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=23:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_sweep/logs/pretrain_r${k_num}of8.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_sweep/pretrain.py --cube_size 222 --seed $SEED --d_model 512 --n_layers 8 --n_heads 8 --wd 0.01 --lr 0.00001 --batch_size 64 --data_path $data_path --num_epochs $NUM_EPOCHS --exp_suffix $suffix
EOF
done

# 8/8 = 100% pretrain (uses full D1 file)
suffix="_r8of8"
data_path="${DATA_BASE}.csv"
ckpt="${CKPTS}/pretrain_seed_${SEED}_512d_8L_8H${suffix}_epoch${NUM_EPOCHS}.pt"
if [ -f "$ckpt" ]; then
    echo "SKIP (checkpoint exists): $ckpt"
else
    echo "Submitting pretrain: ratio=8/8 (pretrain-only, full D1), ${NUM_EPOCHS} epochs"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=pt_r8of8
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=23:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_sweep/logs/pretrain_r8of8.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_sweep/pretrain.py --cube_size 222 --seed $SEED --d_model 512 --n_layers 8 --n_heads 8 --wd 0.01 --lr 0.00001 --batch_size 64 --data_path $data_path --num_epochs $NUM_EPOCHS --exp_suffix $suffix
EOF
fi

echo "All pretrain jobs submitted (8 total, ${NUM_EPOCHS} epochs each)."
