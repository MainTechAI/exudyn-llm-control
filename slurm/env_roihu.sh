# Shared environment for Roihu-GPU (GH200, aarch64). Sourced by the setup and job scripts.
# Needs PROJECT (e.g. project_2001234); inside a Slurm job it defaults to the job's account.
# CSC has deprecated conda environments on its file systems: this uses CSC's vLLM module (which includes
# PyTorch) plus a small venv on top, see https://docs.csc.fi/support/tutorials/python-usage-guide/
PROJECT=${PROJECT:-$SLURM_JOB_ACCOUNT}
if [ -z "$PROJECT" ]; then
    echo "PROJECT is not set (expected e.g. project_2001234)" >&2
    return 1 2>/dev/null || exit 1
fi

module purge
module load python-vllm/0.29.0   # TRL supports vLLM 0.22-0.32

export VENV=/projappl/$PROJECT/$USER/venvs/exuctrl
export HF_HOME=/scratch/$PROJECT/$USER/hf              # model downloads (large, re-downloadable)
export PIP_CACHE_DIR=/scratch/$PROJECT/$USER/pip-cache  # keep pip's cache out of $HOME
export TOKENIZERS_PARALLELISM=false
export WORKERS=${WORKERS:-64}   # grader processes; leaves 8 of the 72 Grace cores for vLLM and the trainer

if [ -f "$VENV/bin/activate" ]; then
    source "$VENV/bin/activate"
fi
