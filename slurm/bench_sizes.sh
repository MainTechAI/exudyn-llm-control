#!/bin/bash
# Submit one benchmark job per model, then build the comparison report when all are done:
#   bash slurm/bench_sizes.sh
#   python scripts/report.py runs/Qwen_Qwen2.5-Coder-0.5B-Instruct.jsonl ... --out runs/sizes.md
for M in Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct \
         Qwen/Qwen2.5-Coder-3B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct; do
  sbatch --export=ALL,MODEL="$M" slurm/bench_vllm_gpu.sh
done
