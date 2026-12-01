#!/bin/bash
# Full experiment on one GH200: baseline eval -> GRPO (vLLM colocate) -> after eval -> reports.
# Submit from the repo root:
#   MODEL=Qwen/Qwen2.5-Coder-3B-Instruct TAG=3b sbatch --account=project_XXXXXXX slurm/train_roihu.sh
# Optional: STEPS (200), PROMPTS_PER_STEP (4), NUM_GENERATIONS (8), MAX_COMPLETION (1536), TRAIN_EPISODES (4),
#           TRAIN_EXTRA (more train_grpo.py flags), and the eval settings of slurm/eval_roihu.sh.
#SBATCH --job-name=exuctrl-train
#SBATCH --partition=gpumedium
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
source slurm/env_roihu.sh
source slurm/lib_roihu.sh
export HF_HUB_OFFLINE=1
trap stop_vllm EXIT

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}
TAG=${TAG:?set TAG, e.g. TAG=1.5b (names the outputs)}
STEPS=${STEPS:-200}
OUT=outputs/grpo-$TAG
print_job_header "train $TAG | $MODEL | $STEPS steps"

echo "=== baseline"
run_eval "roihu-base-$TAG" "$MODEL"

echo "=== GRPO training"
(
    # TRL's colocate mode needs a single-process torch.distributed environment
    export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
    python3 scripts/train_grpo.py --model "$MODEL" --max-steps "$STEPS" \
        --num-generations "${NUM_GENERATIONS:-8}" --prompts-per-step "${PROMPTS_PER_STEP:-4}" \
        --max-completion-length "${MAX_COMPLETION:-1536}" --train-episodes "${TRAIN_EPISODES:-4}" \
        --lr 1e-5 --workers "$WORKERS" --use-vllm --output-dir "$OUT" $TRAIN_EXTRA
)
python3 scripts/plot_training.py "$OUT"

echo "=== after training"
run_eval "roihu-after-$TAG" "$MODEL" "$OUT/final"

python3 scripts/report.py "runs/roihu-base-$TAG.jsonl" "runs/roihu-after-$TAG.jsonl" --out "runs/roihu-before_after-$TAG.md"
python3 scripts/report.py "$OUT/train_rollouts.jsonl" --out "runs/roihu-training_hacks-$TAG.md"
echo "=== done: runs/roihu-before_after-$TAG.md"
