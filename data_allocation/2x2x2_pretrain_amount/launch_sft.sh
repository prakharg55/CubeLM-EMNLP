#!/bin/bash
# Launch SFT jobs for the "fixed SFT, varying pretrain" experiment.
# SFT is ALWAYS 3 epochs on the fixed SFT data (~890K).
# 41 jobs: 1 (0/8, no pretrain) + 8 fractions × 5 pretrain epochs = 41.
#
# All jobs use seed 42.
#
# Run from: ${REPO}/
# Usage: bash claude_222_fixed_sft/launch_sft.sh

SFT_DATA="${DATA_ROOT}/gpt2/data222_complete_faces_threshold_2_train_2starts_new_fxsft_sft_fixed.csv"
CKPTS="${DATA_ROOT}/cubeLM/ckpts"
SEED=42
SFT_EPOCHS=3

mkdir -p ${REPO}/claude_222_fixed_sft/logs

if [ ! -f "$SFT_DATA" ]; then
    echo "ERROR: SFT data not found: $SFT_DATA"
    echo "  Run 'python claude_222_fixed_sft/generate_splits.py' first."
    exit 1
fi

# --- 0/8: No pretrain, SFT from scratch ---
suffix="_fxsft_r0of8"
sft_ckpt="${CKPTS}/sft_seed_${SEED}_512d_8L_8H_datatype_full${suffix}_epoch${SFT_EPOCHS}.pt"
if [ -f "$sft_ckpt" ]; then
    echo "SKIP (exists): $sft_ckpt"
else
    echo "Submitting SFT: no pretrain (0/8), ${SFT_EPOCHS} epochs"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fxsft_r0of8
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=05:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_fixed_sft/logs/sft_r0of8.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_fixed_sft/train.py --cube_size 222 --seed $SEED --d_model 512 --n_layers 8 --n_heads 8 --wd 0.01 --lr 0.00001 --batch_size 64 --task sft --data_type full --data_path $SFT_DATA --num_epochs $SFT_EPOCHS --exp_suffix $suffix
EOF
fi

# --- 1/8 through 8/8: Pretrain (varying epochs) + SFT (fixed 3 epochs) ---
for k_num in 1 2 3 4 5 6 7 8; do
    for N in 1 2 3 4 5; do
        suffix="_fxsft_r${k_num}of8_pt${N}ep"
        pretrain_ckpt="${CKPTS}/pretrain_seed_${SEED}_512d_8L_8H_fxsft_r${k_num}of8_epoch${N}.pt"
        sft_ckpt="${CKPTS}/sft_seed_${SEED}_512d_8L_8H_datatype_full_pretrain${suffix}_epoch${SFT_EPOCHS}.pt"

        if [ -f "$sft_ckpt" ]; then
            echo "SKIP (exists): $sft_ckpt"
            continue
        fi

        if [ ! -f "$pretrain_ckpt" ]; then
            echo "SKIP (pretrain not ready): $pretrain_ckpt"
            continue
        fi

        echo "Submitting SFT: pretrain ${k_num}/8 epoch ${N}, SFT ${SFT_EPOCHS} epochs"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fxsft_r${k_num}of8_pt${N}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=4
#SBATCH --nodes=1
#SBATCH --time=05:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_222_fixed_sft/logs/sft_r${k_num}of8_pt${N}ep.log

module purge
module load anaconda3/2024.6

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_222_fixed_sft/train.py --cube_size 222 --seed $SEED --d_model 512 --n_layers 8 --n_heads 8 --wd 0.01 --lr 0.00001 --batch_size 64 --task sft --data_type full --data_path $SFT_DATA --pretrain_path $pretrain_ckpt --num_epochs $SFT_EPOCHS --exp_suffix $suffix
EOF
    done
done

echo "All SFT jobs submitted (41 total, each ${SFT_EPOCHS} epochs)."
