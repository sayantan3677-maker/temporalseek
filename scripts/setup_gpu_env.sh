#!/usr/bin/env bash
# One-time environment setup on the GPU node (A100). Verifies the driver before installing anything.
set -euo pipefail
nvidia-smi
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq ffmpeg python3-venv rsync >/dev/null
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d /root/venvs/ts-gpu ] || uv venv /root/venvs/ts-gpu --python 3.12
. /root/venvs/ts-gpu/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
uv pip install "transformers>=4.57" "qwen-vl-utils>=0.0.14" sentencepiece protobuf faiss-cpu av numpy \
    pyyaml tqdm pytest pillow huggingface_hub accelerate
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA not visible to PyTorch"
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("GPU_OK", torch.__version__, torch.cuda.get_device_name(0),
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB", float((x @ x).float().abs().mean()) > 0)
PY
