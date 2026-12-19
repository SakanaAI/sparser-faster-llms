#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage="Usage: bash scripts/install.sh [--uv] [--backend auto|cuda|cublasdx]"
backend=auto
PIP=(python -m pip install)
while (( $# )); do
    case "$1" in
        --uv) PIP=(uv pip install --python "$(command -v python)") ;;
        --backend) backend=${2:?Missing backend}; shift ;;
        --backend=*) backend=${1#*=} ;;
        -h|--help) echo "$usage"; exit 0 ;;
        *) echo "$usage" >&2; exit 2 ;;
    esac
    shift
done

if [[ "$backend" == auto ]]; then
    backend=$(python custom_models/twell_backend.py)
fi
case "$backend" in
    cuda) wheel=cu128 ;;
    cublasdx) wheel=cu130 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
echo "Installing TwELL profile $backend ($wheel)"
python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "The pinned FlashAttention wheel requires Python 3.12.")'

if [[ "$backend" == cublasdx ]]; then
    # Resolve the same environment-local path in the installer and both loaders.
    root=$(PYTHONPATH=custom_models python -c 'from twell_backend import mathdx_root; print(mathdx_root())')
    if [[ -z "${MATHDX_HOME:-}" && ! -e "$root" ]]; then
        archive=nvidia-mathdx-26.10.0-cuda13
        sha=09c24eea52010b494ad786cfa2bdbbae24906aa75ca8e85dbb0730a5a647688a
        mkdir -p "$(dirname "$root")"
        tmp=$(mktemp -d "$(dirname "$root")/.mathdx.XXXXXXXX")
        trap 'rm -rf -- "$tmp"' EXIT
        curl -fsSL --retry 3 "https://developer.nvidia.com/downloads/compute/cublasdx/redist/cublasdx/cuda13/$archive.tar.gz" -o "$tmp/package.tar.gz"
        echo "$sha  $tmp/package.tar.gz" | sha256sum -c -
        tar -xzf "$tmp/package.tar.gz" -C "$tmp"
        mv -T "$tmp/$archive/nvidia/mathdx/26.10" "$root"
    fi
    PYTHONPATH=custom_models python -c 'from twell_backend import cublasdx_include_dirs; cublasdx_include_dirs()'
fi

"${PIP[@]}" "torch==2.9.1+$wheel" --index-url "https://download.pytorch.org/whl/$wheel"
"${PIP[@]}" "https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.0/flash_attn-2.7.4+${wheel}torch2.9-cp312-cp312-linux_x86_64.whl"
"${PIP[@]}" ninja -r requirements.txt
