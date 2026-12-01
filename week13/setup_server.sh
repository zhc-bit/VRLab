#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$root"

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'HELP'
Usage: bash setup_server.sh [--course-source /path/to/source/BlockGaussian]
Installs the Week 13 Linux environment in .venv and prepares BlockGaussian source.
Requires Python 3.10, NVIDIA GPU, a CUDA 12 Toolkit with nvcc, and a C++ compiler.
Set VRLAB_PYTHON_BIN to use a specific Python 3.10 and CUDA_HOME to select a toolkit.
HELP
    exit 0
fi
if [[ $# -gt 0 && ( $# -ne 2 || "$1" != "--course-source" ) ]]; then
    echo "Run bash setup_server.sh --help for usage." >&2
    exit 2
fi

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "This setup uses Linux x86_64 wheels." >&2
    exit 1
fi

python_bin="${VRLAB_PYTHON_BIN:-python3.10}"
if ! "$python_bin" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 10))'; then
    echo "Python 3.10 is required. Set VRLAB_PYTHON_BIN to its executable." >&2
    exit 1
fi
if [[ -n "${CUDA_HOME:-}" ]]; then
    nvcc="$CUDA_HOME/bin/nvcc"
else
    nvcc="$(command -v nvcc || true)"
    if [[ -n "$nvcc" ]]; then
        nvcc="$(readlink -f -- "$nvcc")"
        export CUDA_HOME="$(dirname -- "$(dirname -- "$nvcc")")"
    fi
fi
if [[ ! -x "$nvcc" ]]; then
    echo "nvcc is required. Load a CUDA 12 Toolkit (the torch wheel uses CUDA 12.1) or set CUDA_HOME." >&2
    exit 1
fi
nvcc_version="$("$nvcc" --version)"
if [[ "$nvcc_version" != *"release 12."* ]]; then
    echo "Load a CUDA 12 Toolkit for the PyTorch cu121 extensions." >&2
    exit 1
fi
if ! command -v "${CXX:-c++}" >/dev/null; then
    echo "A C++ compiler supported by the CUDA Toolkit is required." >&2
    exit 1
fi

export PIP_CACHE_DIR="$root/.cache/pip"
export XDG_CACHE_HOME="$root/.cache"
export MPLCONFIGDIR="$root/.cache/matplotlib"
export TMPDIR="$root/.cache/tmp"
export TORCH_EXTENSIONS_DIR="$root/.cache/torch_extensions"
export MAX_JOBS="${MAX_JOBS:-2}"
export PYTHONNOUSERSITE=1
mkdir -p -- "$TMPDIR"

"$python_bin" "$root/tools/fetch_source.py" "$@"
if [[ ! -x "$root/.venv/bin/python" ]]; then
    "$python_bin" -m venv "$root/.venv"
fi
export PATH="$root/.venv/bin:$PATH"
python="$root/.venv/bin/python"
"$python" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 10))'
"$python" -m pip install 'setuptools==75.8.0' 'wheel==0.45.1' 'ninja==1.11.1.1' 'numpy==1.26.4'
"$python" -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.1.2+cu121'
"$python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot access CUDA. Run setup on an allocated NVIDIA GPU node.")
print("CUDA device:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__)
PY
"$python" -m pip install -r "$root/tools/requirements.txt"
submodules="$root/source/BlockGaussian/submodules"
"$python" -m pip install --no-build-isolation --no-deps --force-reinstall \
    "$submodules/simple-knn" "$submodules/diff-gaussian-rasterization"
"$python" - <<'PY'
from diff_gaussian_rasterization import GaussianRasterizationSettings
from simple_knn._C import distCUDA2

print("CUDA extensions imported.")
PY
printf 'Setup complete. Python: %s\n' "$python"
