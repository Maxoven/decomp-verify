#!/usr/bin/env bash
# One-time environment setup on Roihu. Run it on a GPU login node (roihu-gpu.csc.fi, ARM/aarch64),
# from the root of this repository:
#
#     bash slurm/setup_env.sh
#
# It builds a virtual environment on top of CSC's PyTorch module, so torch/CUDA come from the module
# and only the missing packages are installed with pip.
set -euo pipefail

PROJECT="${CSC_PROJECT:-project_2022875}"
VENV="/projappl/$PROJECT/venv"

module purge
module load python-pytorch/2.13

if [ ! -d "$VENV" ]; then
  python3 -m venv --system-site-packages "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip
pip install -e ".[gpu]"

mkdir -p "/scratch/$PROJECT/hf_cache" "/scratch/$PROJECT/runs"

python - <<'EOF'
import platform, torch, transformers
print("machine      :", platform.machine())
print("python       :", platform.python_version())
print("torch        :", torch.__version__, "| cuda available on this node:", torch.cuda.is_available())
print("transformers :", transformers.__version__)
EOF
# Download the pinned OpenJev checkpoints now, on the login node, so that GPU time is not spent on downloads.
export HF_HOME="/scratch/$PROJECT/hf_cache"
python slurm/download_models.py

echo "Environment ready: $VENV"
