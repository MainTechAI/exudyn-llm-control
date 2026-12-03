# Running on CSC Roihu

Batch jobs for Roihu-GPU (NVIDIA GH200 nodes, 72 aarch64 Grace cores per GPU). The setup follows CSC's
recommendation: CSC's `python-vllm` module (includes PyTorch) plus a small venv on top. **Do not create conda
environments on CSC's file systems**; CSC has deprecated them ([CSC docs](https://docs.csc.fi/support/tutorials/conda/)).

| Script | What |
|---|---|
| `setup_roihu.sh` | once, on the GPU login node: venv in `/projappl`, install, download models to `/scratch` |
| `test_roihu.sh` | 15-min `gputest` job: tests + references on ARM, grading, vLLM server, 3 GRPO steps |
| `eval_roihu.sh` | benchmark one model, optionally with a trained LoRA adapter |
| `bench_sizes.sh` | submits `eval_roihu.sh` for the Qwen2.5-Coder 0.5B → 7B baselines |
| `bench_feedback.sh` | multi-turn evals with simulation feedback (`EVAL_TURNS=3`): Coder 7B/14B/32B and 14B + run-1 adapter |
| `train_test_roihu.sh` | 15-min check before a long run: real training settings, seconds per step, peak GPU memory |
| `train_roihu.sh` | baseline → GRPO (vLLM colocate) → checkpoint evals (learning curve) → after-eval → reports |
| `env_roihu.sh`, `lib_roihu.sh` | shared environment and helpers (vLLM server start/stop, `run_eval`) |
| `grade_array_cpu.sh` | Roihu-CPU job array for grading big completion files. **Not ported yet** (x86 side, own venv) |

## Steps

```bash
ssh <csc-username>@roihu-gpu.csc.fi           # needs the day's SSH certificate from MyCSC
mkdir -p /projappl/project_XXXXXXX/$USER && cd /projappl/project_XXXXXXX/$USER
git clone https://github.com/<you>/exudyn-llm-control.git && cd exudyn-llm-control

bash slurm/setup_roihu.sh project_XXXXXXX                      # ~10 min incl. ~25 GB of models
sbatch --account=project_XXXXXXX slurm/test_roihu.sh           # must end with "=== all checks passed"
bash slurm/bench_sizes.sh project_XXXXXXX                      # baselines, one job per model
MODEL=Qwen/Qwen2.5-Coder-3B-Instruct TAG=3b sbatch --account=project_XXXXXXX slurm/train_roihu.sh
```

Logs go to `logs/<job-name>-<jobid>.out` (vLLM server logs to `logs/vllm-*.log`), results to `runs/`,
training outputs (adapter, curves, every training rollout) to `outputs/grpo-<TAG>/`.

## How it works

* **Generation** for evals uses a vLLM OpenAI-compatible server started inside the job (`start_vllm` in
  `lib_roihu.sh`, one port per job so jobs can share a node). Trained adapters are served with vLLM's LoRA
  support, so before and after use the same sampler. `EVAL_BACKEND=hf` switches to plain transformers if needed.
* **Training** generates with vLLM in TRL's colocate mode (`--use-vllm`) and grades on the node's CPU cores.
  For 14B models give vLLM more memory (`VLLM_TRAIN_MEM=0.45`); `train_test_roihu.sh` shows whether it fits.
* **Evaluation splits:** `train` = generated instances that training also uses (g0-g19), `train_heldout` = generated
  instances training never sees (g200+, same distribution), `test` = hand-made harder variants, `test_ood` = families
  never trained on. Compare before/after on `train_heldout` and `test`; `train` alone can be memorisation.
* **Grading** is CPU-bound (one Exudyn simulation per episode, one sandboxed child process per controller).
  64 of the 72 cores grade (`WORKERS`); the rest are left for vLLM and the trainer.
* Python steps run directly in the batch step, not via `srun`: recent Slurm versions don't pass
  `--cpus-per-task` on to `srun` steps, and grading would end up on one core.
* Compute nodes may have no internet: models are downloaded on the login node and jobs run with `HF_HUB_OFFLINE=1`.
* No Docker on HPC: grading uses `--sandbox subprocess` (process split + rlimits).

Cost: GPU partitions bill 200 BU per GPU-hour; CPU and memory are not billed separately.
