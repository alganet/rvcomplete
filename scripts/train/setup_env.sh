#!/usr/bin/env bash
# Install the ML stack into the project venv (.venv, Python 3.10).
# torch comes from the CUDA 12.1 wheel index (Pascal sm_61 support under the
# local CUDA 13 driver); everything else from PyPI.
set -euo pipefail
cd "$(dirname "$0")/../.."
PIP=.venv/bin/pip

echo ">> installing torch (cu121) ..."
$PIP install --quiet torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121

echo ">> installing training/export deps ..."
$PIP install --quiet -r scripts/train/requirements.txt

echo ">> versions:"
.venv/bin/python - <<'PY'
import torch, transformers, peft, accelerate
print("torch       ", torch.__version__)
print("cuda avail  ", torch.cuda.is_available())
print("device      ", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("capability  ", torch.cuda.get_device_capability(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__)
print("peft        ", peft.__version__)
try:
    import bitsandbytes as bnb
    print("bitsandbytes", bnb.__version__)
except Exception as e:
    print("bitsandbytes IMPORT FAILED:", e)
PY
echo ">> done."
