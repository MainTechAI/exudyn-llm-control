#!/bin/bash
#SBATCH --job-name=exuctrl-bench
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Usage: sbatch --export=ALL,MODEL=Qwen/Qwen2.5-7B-Instruct slurm/bench_vllm_gpu.sh
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}
SAMPLES=${SAMPLES:-8}
NAME=${NAME:-$(echo "$MODEL" | tr '/:' '__')}
module load python-pytorch/2.10
source ~/venvs/exuctrl/bin/activate
export HF_HOME=${HF_HOME:-/scratch/project_XXXXXXX/$USER/hf}   # model cache on scratch, not $HOME
mkdir -p logs runs

# 1) serve the model on this node
python -m vllm.entrypoints.openai.api_server --model "$MODEL" --port 8000 --max-model-len 8192 \
    --gpu-memory-utilization 0.85 > logs/vllm-$SLURM_JOB_ID.log 2>&1 &
VLLM_PID=$!
for i in $(seq 1 120); do curl -sf localhost:8000/v1/models >/dev/null && break; sleep 10; done

# 2) generate + grade (grading uses the 72 CPU cores; GPU keeps generating)
python scripts/eval.py --backend openai --base-url http://localhost:8000/v1 --model "$MODEL" \
    --split test,test_ood --samples "$SAMPLES" --temperature 0.7 --max-tokens 2048 \
    --concurrency 32 --workers 64 --sandbox subprocess --name "$NAME"

kill $VLLM_PID
