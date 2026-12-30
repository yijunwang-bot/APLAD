"""Never use a GPU with a compute PID, even at zero utilization."""
import subprocess
import os
import sys
import time
from pathlib import Path


def eligible(evaluation=False):
    roots = {
        Path('/data3/miaomingze/vad_tiny_trainval_partial_50ep_20261213'): ('1', '3', '5'),
        Path('/data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213'): ('1', '6', '7'),
    }
    root = Path.cwd().resolve()
    if os.environ.get("APLAD_VAD_NODE"):
        node = os.environ["APLAD_VAD_NODE"]
        if node == "11" and root.parent == Path("/data3/miaomingze"):
            return ("1", "3", "5")
        if node == "5" and root.parent == Path("/data7/miaomingze"):
            return ("1", "2", "3", "4", "5", "6", "7") if evaluation else ("1", "6", "7")
        raise ValueError("Unexpected VAD server or run directory")
    if root not in roots:
        raise ValueError('No GPU allocation configured for ' + str(root))
    if evaluation and root == Path('/data7/miaomingze/vad_tiny_trainval_partial_50ep_20261213'):
        return ('1', '2', '3', '4', '5', '6', '7')
    return roots[root]


def query(kind, fields):
    cmd = ["nvidia-smi", "--query-" + kind + "=" + fields, "--format=csv,noheader,nounits"]
    return [list(map(str.strip, row.split(","))) for row in
            subprocess.check_output(cmd, universal_newlines=True).splitlines() if row.strip()]


def idle():
    gpu = query("gpu", "index,uuid,memory.used,utilization.gpu")
    busy = {row[0] for row in query("compute-apps", "gpu_uuid,pid")}
    return {i for i, uuid, used, util in gpu if uuid not in busy and used.isdigit()
            and int(used) < 100 and util == "0"}


def available(index, evaluation=False):
    if index not in eligible(evaluation=evaluation):
        raise ValueError('GPU outside the allocation for this experiment root')
    for trial in range(2):
        if index not in idle():
            return None
        if trial == 0:
            time.sleep(3)
    return dict(query("gpu", "index,uuid"))[index]


if __name__ == "__main__":
    uuid = available(sys.argv[1])
    if uuid is None:
        raise SystemExit("GPU occupied or not verifiably free")
    print(uuid)
