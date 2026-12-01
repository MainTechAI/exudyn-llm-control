#!/bin/bash
# One-time setup. Run on the Roihu GPU login node (roihu-gpu.csc.fi), from the repo root:
#   bash slurm/setup_roihu.sh project_XXXXXXX
# Models to download (default: the Qwen2.5-Coder 0.5B-7B size sweep):
#   MODELS="Qwen/Qwen2.5-Coder-1.5B-Instruct" bash slurm/setup_roihu.sh project_XXXXXXX
set -eo pipefail
export PROJECT=${1:?usage: bash slurm/setup_roihu.sh project_XXXXXXX}
source slurm/env_roihu.sh

mkdir -p "$(dirname "$VENV")" "$HF_HOME" "$PIP_CACHE_DIR" logs runs

# venv on top of the module: torch/CUDA/vLLM come from the module, only missing packages are added
if [ ! -f "$VENV/bin/activate" ]; then
    python3 -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"

# Pin what the module already provides, so pip can't swap out its CUDA builds
CONSTRAINTS="$(dirname "$VENV")/constraints-$(basename "$VENV").txt"
python3 - > "$CONSTRAINTS" <<'EOF'
from importlib.metadata import version, PackageNotFoundError
for pkg in ("torch", "vllm", "triton", "xformers", "flashinfer-python"):
    try:
        print(f"{pkg}=={version(pkg)}")
    except PackageNotFoundError:
        pass
EOF
echo "--- pinned from module:"; cat "$CONSTRAINTS"
pip install -c "$CONSTRAINTS" -e ".[dev,eval,train]" matplotlib

echo "--- versions"
python3 -c "import exudyn, numpy, scipy, torch, transformers, trl, peft, vllm; print('exudyn', exudyn.__version__, '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__, '| vllm', vllm.__version__)"
uname -m

# Compute nodes may not have internet access: download models here, jobs run with HF_HUB_OFFLINE=1
MODELS=${MODELS:-"Qwen/Qwen2.5-Coder-0.5B-Instruct Qwen/Qwen2.5-Coder-1.5B-Instruct Qwen/Qwen2.5-Coder-3B-Instruct Qwen/Qwen2.5-Coder-7B-Instruct"}
for m in $MODELS; do
    echo "--- downloading $m"
    python3 -c "from huggingface_hub import snapshot_download as d; print(d('$m'))"
done
echo "setup done. Next: sbatch --account=$PROJECT slurm/test_roihu.sh"
