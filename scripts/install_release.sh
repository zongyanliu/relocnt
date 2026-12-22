#!/usr/bin/env bash
# Install ntermset from the wheel attached to the matching GitHub release.
# Run inside an activated virtual environment.
set -euo pipefail

VERSION="${NTERMSET_VERSION:-0.2.0}"
REPO="${NTERMSET_REPO:-zongyanliu/ntermset}"
WHEEL="ntermset-${VERSION}-py3-none-any.whl"
URL="https://github.com/${REPO}/releases/download/v${VERSION}/${WHEEL}"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
  echo "No virtual environment is active. Run 'uv venv && source .venv/bin/activate' first." >&2
  exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [[ -f "dist/${WHEEL}" ]]; then
  echo "Using the local wheel dist/${WHEEL}"
  cp "dist/${WHEEL}" "$tmp/"
else
  echo "Downloading ${URL}"
  curl -fL --retry 3 -o "$tmp/${WHEEL}" "$URL"
fi

# The CPU index must be used on its own for torch; combined with PyPI it loses to the
# CUDA build, which is several gigabytes larger and no faster for this head.
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install "$tmp/${WHEEL}"

echo
echo "Checking that the release reproduces."
ntermset-selfcheck
