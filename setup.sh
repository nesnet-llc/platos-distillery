#!/usr/bin/env bash
# Linux / macOS setup: makes .venv, installs torch, then requirements.txt.
#   ./setup.sh            CUDA build of torch on Linux, the default wheel on macOS
#   TORCH_INDEX=https://download.pytorch.org/whl/cpu ./setup.sh   CPU only
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
    echo "Creating venv at $(pwd)/.venv"
    "$PYTHON" -m venv .venv
fi
py=.venv/bin/python
"$py" -m pip install --upgrade pip

if [ -n "${TORCH_INDEX:-}" ]; then
    "$py" -m pip install torch --index-url "$TORCH_INDEX"
elif [ "$(uname)" = "Darwin" ]; then
    "$py" -m pip install torch
else
    ok=0
    for idx in https://download.pytorch.org/whl/cu132 https://download.pytorch.org/whl/cu130 https://download.pytorch.org/whl/cu126; do
        echo "Trying torch from $idx ..."
        if "$py" -m pip install torch --index-url "$idx"; then ok=1; break; fi
    done
    [ "$ok" = 1 ] || { echo "Could not install a CUDA build of torch. Set TORCH_INDEX to pick one." >&2; exit 1; }
fi

"$py" -m pip install -r requirements.txt
"$py" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
echo "Setup complete. Next: $py download_models.py"
