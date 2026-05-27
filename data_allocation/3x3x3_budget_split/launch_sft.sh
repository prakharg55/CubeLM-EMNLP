#!/bin/bash
# Launch all 3x3x3 leq11 SFT jobs for the sweep.
# 40 jobs total: 8 ratios × 5 epoch configs.
#
# All jobs use the same seed (42).
#
# Run from: ${REPO}/
# Usage: bash claude_333_sweep/launch_sft.sh
#
# NOTE: Pretrain checkpoints must exist first (launch_pretrain.sh).

DATA_BASE="${DATA_ROOT}/3x3x3_home/claude_data333_complete_faces_train_3_150starts_uniform_leq11_split_sft"
CKPTS="${REPO}/ckpts"
SEED=42

mkdir -p ${REPO}/claude_333_sweep/logs

for N in 1 2 3 4 5; do

    # --- 0/8: SFT only (no pretrain) ---
    suffix="_r0of8"
    sft_ckpt="${CKPTS}/sft_seed_${SEED}_1024d_16L_16H_datatype_full${suffix}_epoch${N}.pt"
    if [ -f "$sft_ckpt" ]; then
        echo "SKIP (exists): $sft_ckpt"
    else
        echo "Submitting SFT-only: ${N} epochs (0/8)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=sft333_r0of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=04:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_sweep/logs/sft_r0of8_${N}ep.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_sweep/train.py --cube_size 333 --seed $SEED --d_model 1024 --n_layers 16 --n_heads 16 --wd 0.01 --lr 0.0001 --batch_size 128 --task sft --data_type full --data_path ${DATA_BASE}.csv --num_epochs $N --exp_suffix $suffix
EOF
    fi

    # --- 1/8 through 7/8: Pretrain+SFT ---
    for k_num in 1 2 3 4 5 6 7; do
        suffix="_r${k_num}of8"
        sft_data="${DATA_BASE}_${k_num}of8_pt2.csv"
        pretrain_ckpt="${CKPTS}/pretrain_seed_${SEED}_1024d_16L_16H${suffix}_epoch${N}.pt"
        sft_ckpt="${CKPTS}/sft_seed_${SEED}_1024d_16L_16H_datatype_full_pretrain${suffix}_epoch${N}.pt"

        if [ -f "$sft_ckpt" ]; then
            echo "SKIP (exists): $sft_ckpt"
            continue
        fi

        if [ ! -f "$sft_data" ]; then
            echo "ERROR: SFT data not found: $sft_data"
            echo "  Run 'python claude_333_sweep/generate_splits.py' first."
            exit 1
        fi

        if [ ! -f "$pretrain_ckpt" ]; then
            echo "SKIP (pretrain not ready): $pretrain_ckpt"
            continue
        fi

        echo "Submitting pretrain+SFT: ${N} epochs (${k_num}/8)"
        sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=sft333_r${k_num}of8_${N}e
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=04:55:00
#SBATCH --export=ALL
#SBATCH --output=${REPO}/claude_333_sweep/logs/sft_pretrain_r${k_num}of8_${N}ep.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate

cd ${REPO}
export PYTHONPATH=${REPO}:\$PYTHONPATH
python3 claude_333_sweep/train.py --cube_size 333 --seed $SEED --d_model 1024 --n_layers 16 --n_heads 16 --wd 0.01 --lr 0.0001 --batch_size 128 --task sft --data_type full --data_path $sft_data --pretrain_path $pretrain_ckpt --num_epochs $N --exp_suffix $suffix
EOF
    done
done

echo "All SFT jobs submitted (40 total)."
