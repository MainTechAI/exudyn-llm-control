#!/bin/bash
# Benchmark one model (optionally with a trained LoRA adapter) on one GH200. Submit from the repo root:
#   MODEL=Qwen/Qwen2.5-Coder-7B-Instruct sbatch --account=project_XXXXXXX slurm/eval_roihu.sh
#   MODEL=... ADAPTER=outputs/grpo-3b/final NAME=roihu-after-3b sbatch --account=project_XXXXXXX slurm/eval_roihu.sh
# Optional: NAME (default roihu-<model>), EVAL_SPLIT (all), EVAL_SAMPLES (8), EVAL_MAX_TOKENS (2048),
#           EVAL_BACKEND (vllm | hf), EVAL_EXTRA (more eval.py flags, e.g. "--no-thinking"),
#           EVAL_TURNS (1; >1 = multi-turn with simulation feedback, set VLLM_MAX_LEN=16384 too).
#SBATCH --job-name=exuctrl-eval
#SBATCH --partition=gpumedium
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
source slurm/env_roihu.sh
source slurm/lib_roihu.sh
export HF_HUB_OFFLINE=1
trap stop_vllm EXIT

MODEL=${MODEL:?set MODEL, e.g. MODEL=Qwen/Qwen2.5-Coder-7B-Instruct}
NAME=${NAME:-roihu-$(basename "$MODEL")}
print_job_header "eval $NAME | $MODEL | adapter ${ADAPTER:-none} | backend ${EVAL_BACKEND:-vllm}"
run_eval "$NAME" "$MODEL" "$ADAPTER"
echo "=== done: runs/$NAME.md"
