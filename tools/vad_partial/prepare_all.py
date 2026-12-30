"""CPU-only pipeline, bounded to the original processes and this directory."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from paths import SCRIPTS


def run(name, args):
    print(time.ctime(), name, "start", flush=True)
    with (Path("logs")/(name+".log")).open("a") as log:
        subprocess.run([sys.executable, "-uB", str(SCRIPTS / args[0]), *args[1:]], stdout=log, stderr=subprocess.STDOUT,
                       check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    print(time.ctime(), name, "done", flush=True)


def main(pids):
    assert len(pids) == 3 and not os.environ.get("CUDA_VISIBLE_DEVICES")
    with Path("checks/prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic()+7200
        for stage, pid in zip(("sensors", "can", "maps"), pids):
            while not Path("checks", stage+".json").exists():
                if time.monotonic() > deadline or not Path("/proc", str(int(pid))).exists():
                    raise RuntimeError(stage + " not ready, inspect logs")
                time.sleep(15)
            print(time.ctime(), stage, "verified", flush=True)
        if not Path("inputs/val/audit.json").exists():
            run("convert", ["prepare.py", "convert"])
        run("val_maps", ["evaluate.py", "map"])
        print("DATA_READY", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
