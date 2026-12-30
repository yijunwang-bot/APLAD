"""Launch one named experiment stage, never wait for or reserve a GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import gpu_check
from paths import PYTHONPATH, SCRIPTS

ROOT = Path.cwd().resolve()
ENV = "/root/miniconda3/envs/runtime-hipad-env"
JOBS = ("train.py", "verify.py", "verify_hidden.py", "evaluate.py", "io_cache.py", "check_masks.py")


def spawn(name, device, command):
    if not name.replace("_", "").isalnum() or command[0] not in JOBS:
        raise ValueError(command)
    assert Path.cwd() == ROOT and sys.executable == ENV+"/bin/python"
    assert os.environ["CONDA_PREFIX"] == ENV
    with Path("checks/start.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        uuid = ""
        if device != "cpu":
            evaluation = command[0] == 'evaluate.py' and len(command) > 1 and command[1] in ('smoke', 'infer')
            uuid = gpu_check.available(device, evaluation=evaluation)
            if uuid is None:
                raise SystemExit("GPU not idle; not launched")
        # PyTorch 1.13's NVML counter can report zero when filtering by UUID.
        visible = ""
        if uuid:
            order = sorted(gpu_check.query("gpu", "pci.bus_id,uuid"))
            visible = str([v for _,v in order].index(uuid))
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=visible,
                   EXPECTED_GPU_UUID=uuid, PYTHONPATH=PYTHONPATH,
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="1", PYTHONHASHSEED="42")
        now = time.strftime("%Y%m%d_%H%M%S")
        log_path = ROOT / "logs" / (name+"_"+now+".log")
        args = [sys.executable, "-uB", str(SCRIPTS / command[0]), *command[1:]]
        with log_path.open("x") as log:
            proc = subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
        event = dict(pid=proc.pid, device=device, uuid=uuid, job=name, start=now, cwd=str(ROOT),
                     command=args, log=str(log_path))
        with Path("logs/launches.jsonl").open("a") as ledger:
            ledger.write(json.dumps(event)+"\n")
        print(json.dumps(event), flush=True)
        return event


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("device", choices=("cpu",)+gpu_check.eligible(evaluation=True))
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    spawn(args.name, args.device, args.command)
