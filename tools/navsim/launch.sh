#!/usr/bin/env bash
# The VAD and NAVSIM prefixes must stay separate.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${RUN_ROOT:?set RUN_ROOT to a dedicated scratch directory}"
NAVSIM_ROOT=${NAVSIM_ROOT:-"$here/../../external/models/navsim"}
[[ -f "$NAVSIM_ROOT/navsim/__init__.py" ]] || { echo "Invalid NAVSIM_ROOT" >&2; exit 2; }
: "${NUPLAN_PARENT:?set NUPLAN_PARENT}"
: "${APL_ENVS:?set APL_ENVS to the NAVSIM envs directory}"
source "${CONDA_SH:-/mnt/sdc/miniconda3/etc/profile.d/conda.sh}"
export CONDA_ENVS_PATH="$APL_ENVS"
conda activate "$APL_ENVS/APL_wyj"
set -u
export HOME="$RUN_ROOT/home" TMPDIR="$RUN_ROOT/tmp" XDG_CACHE_HOME="$RUN_ROOT/cache"
export MPLCONFIGDIR="$RUN_ROOT/config" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export NUPLAN_MAPS_ROOT="$RUN_ROOT/maps"
export PYTHONPATH="$here/../../src:$NAVSIM_ROOT:$NUPLAN_PARENT"
CPU_THREADS=${CPU_THREADS:-6}
export OMP_NUM_THREADS="$CPU_THREADS" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS="$CPU_THREADS"
export CUDA_VISIBLE_DEVICES=""
entry=cold_start.py
if [[ "$1" == "compare" ]]; then
    entry=compare.py
    shift
fi
exec "$CONDA_PREFIX/bin/python" -B -u "$here/$entry" --navsim "$NAVSIM_ROOT" "$@"
