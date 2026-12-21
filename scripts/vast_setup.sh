#!/usr/bin/env bash
# One-time setup on a rented GPU box (e.g. Vast.ai with a recent PyTorch image).
# Run from the repo root on the box, with your Hugging Face read token in HF_TOKEN:
#     HF_TOKEN=hf_... bash scripts/vast_setup.sh
set -euo pipefail

: "${HF_TOKEN:?set HF_TOKEN to your Hugging Face read token}"
MODEL=$(python -c "import yaml; print(yaml.safe_load(open('configs/base.yaml'))['model']['name'])")

nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# The image's CUDA build of torch already satisfies "torch"; this installs the rest.
pip install -q -r requirements.txt
pip install -q hf_transfer

# Save the token for later sessions and download the model weights once (~16 GB).
hf auth login --token "$HF_TOKEN"
HF_HUB_ENABLE_HF_TRANSFER=1 hf download "$MODEL" --exclude "original/*"

mkdir -p logs results
echo
echo "Setup done. Smoke test (a few minutes):"
echo "    python scripts/10_collect.py --limit 32"
