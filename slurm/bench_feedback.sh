#!/bin/bash
# Multi-turn benchmark with simulation feedback (phase A: no training). Run on the Roihu GPU login node:
#   bash slurm/bench_feedback.sh project_XXXXXXX
# One eval job per model; each conversation gets up to TURNS answers (default 3), with feedback from a test run
# on the nominal plant after each answer. Turn 1 is the single-turn benchmark, so every job also contains its
# own single-turn baseline. Results: runs/roihu-fb<TURNS>-<name>.{jsonl,summary.json,md}
#
# Default models: Qwen2.5-Coder 7B, 14B, 32B, and 14B with the run-1 GRPO adapter (if present).
# Other models: MODELS="Qwen/A Qwen/B" bash slurm/bench_feedback.sh project_XXXXXXX
set -eo pipefail
PROJECT=${1:?usage: bash slurm/bench_feedback.sh project_XXXXXXX}
cd "$(dirname "$0")/.."
mkdir -p logs
TURNS=${TURNS:-3}
MODELS=${MODELS:-"Qwen/Qwen2.5-Coder-7B-Instruct Qwen/Qwen2.5-Coder-14B-Instruct Qwen/Qwen2.5-Coder-32B-Instruct"}

submit() {   # submit NAME MODEL [ADAPTER]
    local name=$1 model=$2 adapter=$3
    local j
    j=$(env EVAL_TURNS="$TURNS" VLLM_MAX_LEN=16384 MODEL="$model" ADAPTER="$adapter" NAME="roihu-fb$TURNS-$name" \
        sbatch --parsable --account="$PROJECT" --job-name="fb$TURNS-$name" --time=04:00:00 slurm/eval_roihu.sh)
    echo "submitted $j  $name ($model${adapter:+ + $adapter}, $TURNS turns)"
}

for m in $MODELS; do
    submit "$(basename "$m")" "$m"
done
if [ -z "${SKIP_ADAPTER:-}" ] && [ -d outputs/grpo-14b/final ]; then
    submit "Qwen2.5-Coder-14B-Instruct-grpo1" "Qwen/Qwen2.5-Coder-14B-Instruct" "outputs/grpo-14b/final"
fi
echo "Follow with: squeue --me    (logs: logs/fb$TURNS-*.out)"
