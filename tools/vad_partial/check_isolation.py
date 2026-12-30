"""Check both the shell launch environment and the Python job environment."""
import os
from pathlib import Path
import subprocess
import sys

from paths import PYTHONPATH, SCRIPTS, VAD


def check(full):
    import sitecustomize
    if Path(sitecustomize.__file__).resolve() != SCRIPTS / "isolation/sitecustomize.py":
        raise RuntimeError("APLAD isolation hook not active")
    sitecustomize.verify()
    if full:
        import experiment, prepare, partial_v2_start, train, evaluate, partial_v2, gpu_check
        from mmcv import Config
        import projects.mmdet3d_plugin as plugin
        if Path(plugin.__file__).resolve() != VAD / "projects/mmdet3d_plugin/__init__.py":
            raise RuntimeError("Wrong VAD plugin")
        cfg = Config.fromfile(str(VAD / "projects/configs/VAD/VAD_tiny_e2e.py"))
        if cfg.model.type != "VAD":
            raise RuntimeError("Wrong model configuration")
        sitecustomize.verify()
        print("VAD_CHECK_OK", sys.executable, plugin.__file__, gpu_check.eligible(), flush=True)


if __name__ == "__main__":
    full = "--full" in sys.argv
    check(full)
    if "--child" not in sys.argv:
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--child",
                        *sys.argv[1:]], env=dict(os.environ, PYTHONPATH=PYTHONPATH), check=True)
    print("ISOLATION_OK", "child" if "--child" in sys.argv else "parent", flush=True)
