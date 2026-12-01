#!/bin/bash
#SBATCH --job-name=exuctrl-grpo
#SBATCH --account=project_XXXXXXX
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
MODEL=${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}
module load python-pytorch/2.10
source ~/venvs/exuctrl/bin/activate
export HF_HOME=${HF_HOME:-/scratch/project_XXXXXXX/$USER/hf}
python scripts/train_grpo.py --model "$MODEL" --max-steps 300 --num-generations 8 --prompts-per-step 4 \
    --max-completion-length 1536 --train-episodes 4 --workers 64 --output-dir "outputs/grpo-$(basename $MODEL)" \
    ${USE_VLLM:+--use-vllm}
python scripts/eval.py --backend hf --model "$MODEL" --adapter "outputs/grpo-$(basename $MODEL)/final" \
    --split test,test_ood --samples 8 --workers 64 --name "after-$(basename $MODEL)"
