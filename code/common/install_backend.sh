#!/usr/bin/env bash
set -euo pipefail

BACKEND=${GAUGELOCK_2DGS_SOURCE:-/workspace/external/2d-gaussian-splatting-gaugelock}
VENV=${GAUGELOCK_VENV:-/workspace/venvs/gaugelock-gs}
COMMIT=335ad612f2e783a4e57b9cbc4d1e167bd599fc98

if test -e "$BACKEND"; then
  test -d "$BACKEND/.git" || { echo "STOP: partial backend exists: $BACKEND"; exit 1; }
else
  git clone --recursive https://github.com/hbb1/2d-gaussian-splatting.git "$BACKEND"
fi

git -C "$BACKEND" fetch origin "$COMMIT"
git -C "$BACKEND" checkout --detach "$COMMIT"
git -C "$BACKEND" submodule update --init --recursive
test "$(git -C "$BACKEND" rev-parse HEAD)" = "$COMMIT"

if test ! -x "$VENV/bin/python"; then
  python3 -m venv --system-site-packages "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip setuptools wheel ninja
"$VENV/bin/python" -m pip install \
  numpy \
  Pillow \
  scipy \
  tqdm \
  plyfile \
  opencv-python-headless \
  lpips==0.1.4

"$VENV/bin/python" -m pip install --no-build-isolation \
  "$BACKEND/submodules/diff-surfel-rasterization"
"$VENV/bin/python" -m pip install --no-build-isolation \
  "$BACKEND/submodules/simple-knn"

env PYTHONPATH="$BACKEND" "$VENV/bin/python" - <<'PY'
import torch
import diff_surfel_rasterization as dsr
from simple_knn._C import distCUDA2

assert torch.cuda.is_available(), "CUDA unavailable"
# This experiment requires the native free-opacity 2DGS renderer, not the old
# RootSplat mass-patched extension.
assert not hasattr(dsr, "ROOTSPLAT_MASS_MODE"), "Wrong patched rasterizer imported"
print("torch:", torch.__version__)
print("gpu:", torch.cuda.get_device_name(0))
print("official native 2DGS CUDA imports: PASS")
PY

echo "GAUGELOCK 2DGS BACKEND: PASS"
echo "backend: $BACKEND"
echo "venv:   $VENV"
