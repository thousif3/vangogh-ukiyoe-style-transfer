#!/usr/bin/env bash
# One-time setup. Creates everything under the project root (venv, pip cache, HF/torch caches, datasets).
# Usage: bash scripts/env_setup.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p cache/pip cache/hf cache/torch data results logs

if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
export PIP_CACHE_DIR="$ROOT/cache/pip" HF_HOME="$ROOT/cache/hf" TORCH_HOME="$ROOT/cache/torch"

pip install --quiet --upgrade pip
# CUDA 12.8 wheels, same as the Project 3 server setup that is known to work on the A16 GPUs
pip install --quiet torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install --quiet -r requirements.txt
pip freeze > results/env_freeze.txt
python - <<'EOF'
import torch, torchvision, diffusers, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
print("torchvision", torchvision.__version__, "diffusers", diffusers.__version__, "transformers", transformers.__version__)
EOF
echo "ENV_SETUP_OK"
