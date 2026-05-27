#!/bin/bash
# Launch SFT jobs for the 3x3x3 "fixed SFT, varying pretrain" experiment.
# SFT is ALWAYS 3 epochs on the fixed SFT data (~400K).
# 41 jobs: 1 (0/8, no pretrain) + 8 fractions × 5 pretrain epochs = 41.
#
# All jobs use seed 42.
#
# Run from: ${REPO}/
# Usage: bash claude_333_fixed_sft/launch_sft.sh

SFT_DATA="${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11_fxsft_sft_fixed.csv"
CKPTS="${REPO}/ckpts"
SEED=42
SFT_EPOCHS=3

mkdir -p ${REPO}/claude_333_fixed_sft/logs

if [ ! -f "$SFT_DATA" ]; then
    echo "ERROR: SFT data not found: $SFT_DATA"
    echo "  Run 'python claude_333_fixed_sft/generate_splits.py' first."
    exit 1
fi

# --- 0/8: No pretrain, SFT from scratch ---
suffix="_fxsft_r0of8"
sft_ckpt="${CKPTS}/sft_seed_${SEED}_1024d_16L_16H_datatype_full${suffix}_epoch${SFT_EPOCHS}.pt"
if [ -f "$sft_ckpt" ]; then
    echo "SKIP (exists): $sft_ckpt"
else
    echo "Submitting SFT: no pretrain (0/8), ${SFT_EPOCHS} epochs"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=fx333sft_r0of8
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=04:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fixed_sft/logs/sft_r0of8.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fixed_sft/train.py --cube_size 333 --seed $SEED --d_model 1024 --n_layers 16 --n_heads 16 --wd 0.01 --lr 0.0001 --batch_size 128 --task sft --data_type full --data_path $SFT_DATA --num_epochs $SFT_EPOCHS --exp_suffix $suffix
EOF
fi

# --- 1/8 through 8/8: Pretrain (varying epochs) + SFT (fixed 3 epochs) ---
for k_num in 1 2 3 4 5 6 7 8; do
    for N in 1 2 3 4 5; do
        suffix="_fxsft_r${k_num}of8_pt${N}ep"
        pretrain_ckpt="${CKPTS}/pretrain_seed_${SEED}_1024d_16L_16H_fxsft_r${k_num}of8_epoch${N}.pt"
        sft_ckpt="${CKPTS}/sft_seed_${SEED}_1024d_16L_16H_datatype_full_pretrain${suffix}_epoch${SFT_EPOCHS}.pt"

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
#SBATCH --job-name=fx333sft_r${k_num}of8_pt${N}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=04:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_fixed_sft/logs/sft_r${k_num}of8_pt${N}ep.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_fixed_sft/train.py --cube_size 333 --seed $SEED --d_model 1024 --n_layers 16 --n_heads 16 --wd 0.01 --lr 0.0001 --batch_size 128 --task sft --data_type full --data_path $SFT_DATA --pretrain_path $pretrain_ckpt --num_epochs $SFT_EPOCHS --exp_suffix $suffix
EOF
    done
done

echo "All SFT jobs submitted (41 total, each ${SFT_EPOCHS} epochs)."
