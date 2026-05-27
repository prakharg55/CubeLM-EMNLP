#!/bin/bash
# Launch probing jobs on the 3x3x3 fig4 SFT/PT+SFT/Joint training-strategy variants.
#
# Probes 30 models total (6 variants × 5 seeds), skipping pretrain-only and GRPO:
#
#   Variant pattern (after push_to_hub renaming):
#     sft_seed_{seed}_fig4_d1                (SFT on D1)
#     sft_seed_{seed}_fig4_d1d2              (SFT on D1∪D2)
#     sft_seed_{seed}_pretrain_fig4_d1       (PT then SFT on D1)
#     sft_seed_{seed}_pretrain_fig4_d1d2     (PT then SFT on D1∪D2)
#     joint_seed_{seed}_fig4_d1              (Joint on D1, alpha=1.0)
#     joint_seed_{seed}_fig4_d1d2            (Joint on D1∪D2, alpha=1.0)
#
# These give:
#   - Workshop-style Figure 2 analog: probe the 3 strategies on full data (d1d2)
#   - RQ2 probe-vs-GRPO-gain: probe the 3 strategies on D1 only (d1) since the
#     GRPO post-training is built on top of the d1 variants.
#
# Cluster: <cluster> (Alliance Canada).

HF_MODELS="${DATA_ROOT}/gpt2/final_probes/<user>_models/models_333/fig4"
RESULTS_DIR="${LEGACY_REPO}/final_probes/intermediate_states_results_<user>_models_333_uniform_fig4"
PROBES_DIR="${LEGACY_REPO}/final_probes/intermediate_states_probes_<user>_models_333_uniform_fig4"

mkdir -p "$RESULTS_DIR"
mkdir -p "$PROBES_DIR"
mkdir -p ${REPO}/claude_333_fig4/logs

if [ ! -d "$HF_MODELS" ]; then
    echo "ERROR: HF models directory not found: $HF_MODELS"
    echo "  Run 'python claude_333_fig4/push_to_hub.py' first."
    exit 1
fi

submitted=0
skipped_exists=0
skipped_not_match=0
skipped_in_queue=0

IN_FLIGHT=$(squeue -u "$USER" -h -o "%j" 2>/dev/null)

for model_dir in "$HF_MODELS"/*/; do
    model_dir="${model_dir%/}"
    model_name=$(basename "$model_dir")

    # Filter: SFT/PT+SFT/Joint training-strategy variants only.
    # Skip pretrain-only models (no LM-head training) and grpo_* variants.
    if [[ ! "$model_name" =~ ^(sft|joint)_seed_[0-9]+_(pretrain_)?fig4_d1(d2)?$ ]]; then
        skipped_not_match=$((skipped_not_match + 1))
        continue
    fi

    result_file="${RESULTS_DIR}/${model_name}.json"
    if [ -f "$result_file" ]; then
        echo "SKIP (results exist): $model_name"
        skipped_exists=$((skipped_exists + 1))
        continue
    fi

    job_name="probe333fig4_${model_name}"
    if echo "$IN_FLIGHT" | grep -Fxq "$job_name"; then
        echo "SKIP (in queue): $model_name"
        skipped_in_queue=$((skipped_in_queue + 1))
        continue
    fi

    echo "Submitting probe: $model_name"
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH # --mail-user=<your-email>
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH # --account=<your-account>
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32000M
#SBATCH --time=02:55:00
#SBATCH --export=ALL,MODEL_PATH=${model_dir}
#SBATCH --output=${REPO}/claude_333_fig4/logs/probe_${model_name}.log

module load python/3.12 gcc arrow cuda opencv
source ~/cubeLM_env/bin/activate


cd ${REPO}
python3 claude_333_fig4/claude_intermediate_states.py --model_path "\$MODEL_PATH"
EOF
    submitted=$((submitted + 1))
done

echo ""
echo "Summary:"
echo "  Submitted:           $submitted"
echo "  Skipped (exists):    $skipped_exists"
echo "  Skipped (in queue):  $skipped_in_queue"
echo "  Skipped (non-match): $skipped_not_match"
