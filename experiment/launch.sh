#!/usr/bin/env bash
# Run from an allocated single GPU. Example: GPU=0 bash experiment/launch.sh pilot
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to an allocated physical device index}"
export MUJOCO_EGL_DEVICE_ID="$CUDA_VISIBLE_DEVICES" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export XDG_CACHE_HOME="$PWD/.cache" HF_HOME="$PWD/.cache/huggingface" HF_HUB_OFFLINE=1
export LIBERO_CONFIG_PATH="$PWD/.cache/libero"
export PYTHONPATH="$PWD/deps/VLA-CF:$PWD/deps/CofactVLA/src:$PWD/experiment"
mkdir -p logs runs deps/VLA-CF/libero/datasets
if [ ! -e "$LIBERO_CONFIG_PATH/config.yaml" ]; then
  printf 'n\n' | .sim/bin/python -c 'import libero.libero'
fi
mode=$1
shift
case "$mode" in
  preflight) exec .sim/bin/python -u experiment/preflight.py "$@" ;;
  smoke) exec .sim/bin/python -u experiment/run.py --smoke --out runs/smoke "$@" ;;
  pilot) exec .sim/bin/python -u experiment/run.py --out runs/pilot "$@" ;;
  probe) exec .sim/bin/python -u experiment/probe.py "$@" ;;
  *) echo "Usage: launch.sh preflight|smoke|pilot|probe" >&2; exit 2 ;;
esac
