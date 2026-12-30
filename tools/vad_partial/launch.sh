#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
project=$(cd "$here/../.." && pwd -P)
case "${1:-}" in
    5) parent=/data7/miaomingze ;;
    11) parent=/data3/miaomingze ;;
    *) echo "Usage: bash launch.sh {5|11} RUN_ROOT {check|preflight|job|prepare|native-prepare|native-audit|native-start|native-watch} [args...]" >&2; exit 2 ;;
esac
export APLAD_VAD_NODE=$1
run=$(realpath -e "${2:?RUN_ROOT required}")
stage=${3:?stage required}
shift 3
[[ -d "$run" && "$(dirname "$run")" == "$parent" && "$run" != "$project" ]]
[[ "$(basename "$run")" == aplad_run_* ]]
[[ "$run" != "$parent/vad_tiny_trainval_partial_50ep_20261213" ]] || { echo "Historical run: use a new directory" >&2; exit 2; }
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/miniconda3/envs/runtime-hipad-env
export PYTHONPATH="$here:$project/src:$project:$project/external/models/vad" PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
cd "$run"
py=("$CONDA_PREFIX/bin/python" -B -u)
if [[ "$stage" == check ]]; then
    exec taskset -c 0-9 "${py[@]}" -c 'import experiment, gpu_check, prepare, partial_v2_start, paths, sys
from mmcv import Config
cfg = Config.fromfile(str(paths.VAD / "projects/configs/VAD/VAD_tiny_e2e.py"))
print(sys.executable, paths.VAD, gpu_check.eligible(), cfg.model.type)
print("VAD_CHECK_OK: no training")'
fi
case "$stage" in
    preflight) script=partial_v2_start.py ;;
    job) script=launch.py ;;
    prepare) script=prepare.py ;;
    native-prepare|native-audit|native-start|native-watch)
        [[ "$APLAD_VAD_NODE" == 5 ]]
        case "$stage" in
            native-prepare) script=prepare_activead_native.py ;;
            native-audit) script=audit_activead_native.py ;;
            native-start) script=launch_activead_native.py; set -- --launch 3 ;;
            native-watch) script=watch_activead_native.py; set -- launch --generation 1 ;;
        esac ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
exec taskset -c 0-9 "${py[@]}" "$here/$script" "$@"
