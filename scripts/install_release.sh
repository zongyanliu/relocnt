#!/usr/bin/env bash
# Install the current checkout or a supplied local wheel into an active environment.
set -euo pipefail
if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]]; then
    echo "Activate a virtual environment first, or use uv sync --locked." >&2
    exit 1
fi
if [[ $# -gt 1 || ( $# -eq 1 && ( "$1" != *.whl || ! -f "$1" ) ) ]]; then
    echo "Usage: bash scripts/install_release.sh [path/to/relocnt.whl]" >&2
    exit 2
fi
target="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
if python -m pip --version >/dev/null 2>&1; then
    install=(python -m pip install)
elif command -v uv >/dev/null 2>&1; then
    install=(uv pip install --python "$(python -c 'import sys;print(sys.executable)')")
else
    echo "Install pip or uv in the environment first." >&2
    exit 1
fi
if ! python -c 'import torch' 2>/dev/null; then
    if [[ "$(uname -s)" == Darwin ]]; then
        "${install[@]}" torch
    else
        "${install[@]}" torch --index-url https://download.pytorch.org/whl/cpu
    fi
fi
"${install[@]}" "$target"
relocnt-selfcheck
