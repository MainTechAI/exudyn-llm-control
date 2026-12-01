#!/bin/bash
# Full experiment on one GH200: baseline eval -> GRPO (vLLM colocate) -> checkpoint evals -> after eval -> reports.
# Submit from the repo root:
#   MODEL=Qwen/Qwen2.5-Coder-3B-Instruct TAG=3b sbatch --account=project_XXXXXXX slurm/train_roihu.sh
# Training settings (defaults in brackets):
#   STEPS (200), PROMPTS_PER_STEP (4), NUM_GENERATIONS (8), MAX_COMPLETION (1536), TRAIN_EPISODES (4),
#   TRAIN_TEMPERATURE (1.0), VLLM_TRAIN_MEM (0.35; share of GPU memory for vLLM during training, ~0.45 for 14B),
#   MICRO_BATCH (= NUM_GENERATIONS; completions per backward pass, 1-2 for 14B to fit memory),
#   TRAIN_REWARD (eval | cart; cart = smooth, heavier cart-position term, see scripts/train_grpo.py),
#   BETA (0; KL penalty towards the base model, keeps the policy from collapsing onto one template),
#   INIT_ADAPTER (continue from an earlier run's adapter, e.g. outputs/grpo-14b/final),
#   SAVE_STEPS (50), TRAIN_EXTRA (more train_grpo.py flags)
# Baseline: BASELINE_FROM=runs/<name> reuses an existing eval (same settings!) instead of running it again;
#   otherwise the baseline is MODEL (+ INIT_ADAPTER if set).
# Evaluation: EVAL_CHECKPOINTS (1 = also evaluate every saved checkpoint, for a learning curve on held-out tasks),
#   and the settings of slurm/eval_roihu.sh (EVAL_SAMPLES, EVAL_SPLIT, ...). Evaluation always uses the
#   benchmark score, whatever TRAIN_REWARD is.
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
SAVE_STEPS=${SAVE_STEPS:-50}
OUT=outputs/grpo-$TAG
if [ -n "$INIT_ADAPTER" ] && [ ! -d "$INIT_ADAPTER" ]; then
    echo "INIT_ADAPTER not found: $INIT_ADAPTER" >&2; exit 1
fi
print_job_header "train $TAG | $MODEL | from ${INIT_ADAPTER:-base} | $STEPS steps | reward ${TRAIN_REWARD:-eval} | beta ${BETA:-0} | T=${TRAIN_TEMPERATURE:-1.0} | eval samples ${EVAL_SAMPLES:-8}"

echo "=== baseline"
if [ -n "$BASELINE_FROM" ]; then
    for ext in jsonl summary.json; do cp "$BASELINE_FROM.$ext" "runs/roihu-base-$TAG.$ext"; done
    echo "reused $BASELINE_FROM as baseline"
else
    run_eval "roihu-base-$TAG" "$MODEL" "$INIT_ADAPTER"
fi

echo "=== GRPO training"
(
    # TRL's colocate mode needs a single-process torch.distributed environment
    export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
    python3 scripts/train_grpo.py --model "$MODEL" --max-steps "$STEPS" \
        ${INIT_ADAPTER:+--init-adapter "$INIT_ADAPTER"} \
        --train-reward "${TRAIN_REWARD:-eval}" --beta "${BETA:-0}" \
        --num-generations "${NUM_GENERATIONS:-8}" --prompts-per-step "${PROMPTS_PER_STEP:-4}" \
        ${MICRO_BATCH:+--micro-batch "$MICRO_BATCH"} \
        --max-completion-length "${MAX_COMPLETION:-1536}" --train-episodes "${TRAIN_EPISODES:-4}" \
        --temperature "${TRAIN_TEMPERATURE:-1.0}" --lr 1e-5 --workers "$WORKERS" \
        --use-vllm --vllm-gpu-memory "${VLLM_TRAIN_MEM:-0.35}" \
        --save-steps "$SAVE_STEPS" --save-total-limit $((STEPS / SAVE_STEPS + 1)) \
        --output-dir "$OUT" $TRAIN_EXTRA
)
python3 scripts/plot_training.py "$OUT"

CURVE=("runs/roihu-base-$TAG.jsonl")
if [ "${EVAL_CHECKPOINTS:-1}" = "1" ]; then
    echo "=== checkpoint evals (learning curve)"
    for ck in $(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V); do   # -V: checkpoint-50 before checkpoint-100
        n=${ck##*-}
        [ "$n" -lt "$STEPS" ] || continue          # the final step is the after-eval below
        run_eval "roihu-$TAG-step$n" "$MODEL" "$ck"
        CURVE+=("runs/roihu-$TAG-step$n.jsonl")
    done
fi

echo "=== after training"
run_eval "roihu-after-$TAG" "$MODEL" "$OUT/final"
CURVE+=("runs/roihu-after-$TAG.jsonl")

python3 scripts/report.py "runs/roihu-base-$TAG.jsonl" "runs/roihu-after-$TAG.jsonl" --out "runs/roihu-before_after-$TAG.md"
python3 scripts/report.py "${CURVE[@]}" --out "runs/roihu-curve-$TAG.md"
python3 scripts/report.py "$OUT/train_rollouts.jsonl" --out "runs/roihu-training_hacks-$TAG.md"
echo "=== done: runs/roihu-before_after-$TAG.md, runs/roihu-curve-$TAG.md"
