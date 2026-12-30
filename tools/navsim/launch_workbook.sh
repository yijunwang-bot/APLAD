#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
project=$(cd "$here/../.." && pwd -P)
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/miniconda3/envs/runtime-navsim-env
export PYTHONPATH="$project/src:$project/external/models/navsim" PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=("$CONDA_PREFIX/bin/python" -B -u)
case "${1:-}" in
    check)
        exec "${py[@]}" -c 'import navsim, sys
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from framework.datasets import navsim_admission
from aplad import navsim_initial
print(sys.executable, navsim.__file__, navsim_admission.__file__)
print("NAVSIM_CHECK_OK: no training")' ;;
    inventory) script=workbook_pool_inventory.py ;;
    parity) script=check_workbook_inventory_parity.py ;;
    sensors) script=workbook_sensor_audit.py ;;
    decode) script=workbook_decode_audit.py ;;
    inputs) script=check_workbook_real_inputs.py ;;
    *) echo "Usage: bash launch_workbook.sh {check|inventory|parity|sensors|decode|inputs} [args...]" >&2; exit 2 ;;
esac
shift
exec "${py[@]}" "$here/$script" "$@"
