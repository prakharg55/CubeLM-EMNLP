#!/bin/bash
# Launch all 2x2x2 SFT jobs for the <cluster> sweep.
# 40 jobs total: 8 ratios × 5 epoch configs.
#
# For each ratio and epoch count N:
#   - Load pretrain_epoch{N} checkpoint (except 0/8 which has no pretrain)
#   - SFT for N epochs
#   - Save only final checkpoint
#
# All jobs use the same seed (42).
#
# Run from: ${REPO}/
# Usage: bash claude_222_sweep/launch_sft.sh
#
# NOTE: Pretrain checkpoints must exist first (launch_pretrain.sh).

DATA_BASE="${DATA_ROOT}/gpt2/data222_complete_faces_threshold_2_train_2starts_new_split_sft"
CKPTS="${DATA_ROOT}/cubeLM/ckpts"
SEED=42

mkdir -p ${REPO}/claude_222_sweep/logs

for N in 1 2 3 4 5; do

    # --- 0/8: SFT only (no pretrain) ---
    suffix="_r0of8"
    sft_ckpt="${CKPTS}/sft_seed_${SEED}_512d_8L_8H_datatype_full${suffix}_epoch${N}.pt"
    if [ -f "$sft_ckpt" ]; then
        echo "SKIP (exists): $sft_ckpt"
    else
        echo "Submitting SFT-only: ${N} epochs (0/8)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=sft_r0of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=23:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_sweep/logs/sft_r0of8_${N}ep.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_sweep/train.py --cube_size 222 --seed $SEED --d_model 512 --n_layers 8 --n_heads 8 --wd 0.01 --lr 0.00001 --batch_size 64 --task sft --data_type full --data_path ${DATA_BASE}.csv --num_epochs $N --exp_suffix $suffix
EOF
    fi

    # --- 1/8 through 7/8: Pretrain+SFT ---
    for k_num in 1 2 3 4 5 6 7; do
        suffix="_r${k_num}of8"
        sft_data="${DATA_BASE}_${k_num}of8_pt2.csv"
        pretrain_ckpt="${CKPTS}/pretrain_seed_${SEED}_512d_8L_8H${suffix}_epoch${N}.pt"
        sft_ckpt="${CKPTS}/sft_seed_${SEED}_512d_8L_8H_datatype_full_pretrain${suffix}_epoch${N}.pt"

        if [ -f "$sft_ckpt" ]; then
            echo "SKIP (exists): $sft_ckpt"
            continue
        fi

        if [ ! -f "$sft_data" ]; then
            echo "ERROR: SFT data not found: $sft_data"
            echo "  Run 'python claude_222_sweep/generate_splits.py' first."
            exit 1
        fi

        if [ ! -f "$pretrain_ckpt" ]; then
            echo "SKIP (pretrain not ready): $pretrain_ckpt"
            continue
        fi

        echo "Submitting pretrain+SFT: ${N} epochs (${k_num}/8)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=sft_r${k_num}of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=23:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_sweep/logs/sft_pretrain_r${k_num}of8_${N}ep.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_sweep/train.py --cube_size 222 --seed $SEED --d_model 512 --n_layers 8 --n_heads 8 --wd 0.01 --lr 0.00001 --batch_size 64 --task sft --data_type full --data_path $sft_data --pretrain_path $pretrain_ckpt --num_epochs $N --exp_suffix $suffix
EOF
    done
done

echo "All SFT jobs submitted (40 total)."
