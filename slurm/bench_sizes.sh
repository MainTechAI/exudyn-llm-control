#!/bin/bash
# Baseline size sweep: one eval job per model (they run in parallel when GPUs are free).
# Run on the Roihu GPU login node, from the repo root:
#   bash slurm/bench_sizes.sh project_XXXXXXX
#   MODELS="Qwen/Qwen2.5-Coder-3B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct" bash slurm/bench_sizes.sh project_XXXXXXX
# Results: runs/roihu-base-<model>.{jsonl,summary.json,md}
set -eo pipefail
PROJECT=${1:?usage: bash slurm/bench_sizes.sh project_XXXXXXX}
cd "$(dirname "$0")/.."
mkdir -p logs
MODELS=${MODELS:-"Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-3B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct"}
for m in $MODELS; do
    short=$(basename "$m")
    j=$(MODEL=$m NAME=roihu-base-$short sbatch --parsable --account="$PROJECT" --job-name="bench-$short" slurm/eval_roihu.sh)
    echo "submitted $j  $m"
done
echo "Follow with: squeue --me"
