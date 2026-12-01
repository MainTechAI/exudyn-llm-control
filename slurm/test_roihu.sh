#!/bin/bash
# Smoke test on one GH200 (gputest, max 15 min). Submit from the repo root:
#   sbatch --account=project_XXXXXXX slurm/test_roihu.sh
# Checks, in order: tests + reference controllers on ARM, the grading pipeline, a vLLM server + eval,
# and three GRPO steps with vLLM generation (prints seconds per step).
#SBATCH --job-name=exuctrl-test
#SBATCH --partition=gputest
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
set -eo pipefail
source slurm/env_roihu.sh
source slurm/lib_roihu.sh
export HF_HUB_OFFLINE=1
trap stop_vllm EXIT
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-0.5B-Instruct}
print_job_header "smoke test | $MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "=== 1. environment tests on aarch64"
python3 -m pytest -q -n 16

echo "=== 2. reference controllers (every family, a few generated instances)"
python3 scripts/validate_refs.py --generated 5

echo "=== 3. grading pipeline with the references"
python3 scripts/eval.py --backend ref --workers "$WORKERS" --name smoke-ref --out-dir "$TMPDIR"

echo "=== 4. vLLM server + benchmark on one family"
start_vllm "$MODEL"
python3 scripts/eval.py --backend openai --base-url "$VLLM_URL" --model "$VLLM_MODEL" --families balance \
    --samples 2 --workers "$WORKERS" --name smoke-vllm --out-dir "$TMPDIR"
stop_vllm

echo "=== 5. three GRPO steps with vLLM colocate generation (watch the seconds per step)"
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))
python3 scripts/train_grpo.py --model "$MODEL" --max-steps 3 --num-generations 4 --prompts-per-step 2 \
    --max-completion-length 512 --workers "$WORKERS" --save-steps 1000 --use-vllm --output-dir "$TMPDIR/grpo"
echo "=== all checks passed"
