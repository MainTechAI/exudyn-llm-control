# Running on CSC Roihu

Templates, not tested on Roihu yet: check module versions with `module avail` and set your project.

| Script | Node | What |
|---|---|---|
| `bench_vllm_gpu.sh` | Roihu-GPU, 1x GH200 | serve a model with vLLM, generate + grade the benchmark on the node's 72 Grace cores |
| `bench_sizes.sh` | submits the above for a list of models | Qwen 0.5B -> 7B comparison |
| `grade_array_cpu.sh` | Roihu-CPU job array | grade a big completions file in N parallel shards (decoupled from generation) |
| `train_grpo_gpu.sh` | Roihu-GPU, 1x GH200 | GRPO + LoRA; rewards graded on the node's CPU cores |

Notes
* Roihu-GPU nodes are **aarch64** (Grace CPU). Exudyn publishes aarch64 wheels (checked: 1.14.6 for
  cp311). Install the project in a venv on top of the PyTorch module:
  `module load python-pytorch/2.10 && python -m venv --system-site-packages ~/venvs/exuctrl &&
   source ~/venvs/exuctrl/bin/activate && pip install -e ".[eval,train]"`
* vLLM on GH200: if no CSC module/container provides it, `pip install vllm` may need a matching CUDA/
  aarch64 wheel. Fallback that always works: `--backend hf` in eval.py (slower, same results).
* No Docker on HPC: use `--sandbox subprocess` (process split + rlimits), or Apptainer via
  `--sandbox prefix` with `EXUCTRL_PREFIX="apptainer exec --containall --cleanenv sandbox.sif"`.
* Grading is CPU-bound (Exudyn + one child process per graded controller): give it the cores,
  `--workers $SLURM_CPUS_PER_TASK`.
