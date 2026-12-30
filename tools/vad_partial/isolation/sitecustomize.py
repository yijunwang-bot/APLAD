"""Process-local startup hook, enabled only by the APLAD VAD launchers."""
import importlib.util
import os
from pathlib import Path
import re
import sys


def blocked(path):
    return any(re.sub(r"[-_]", "", part.casefold()).startswith(("evosim", "hipad"))
               for part in Path(path or ".").resolve().parts)


def verify():
    if any(blocked(path) for path in sys.path):
        raise RuntimeError("Unexpected Evo-Sim or HipAD search path")
    if importlib.util.find_spec("evo_core") is not None:
        raise RuntimeError("evo_core is still importable")
    for name, module in list(sys.modules.items()):
        origin = getattr(module, "__file__", None)
        if origin and blocked(origin):
            raise RuntimeError("Unexpected module origin: " + name)


if os.getenv("APLAD_VAD_NODE") in {"5", "11"}:
    # Conda .pth files have already run. Do not modify them or the parent shell.
    try:
        sys.path[:] = [entry for entry in sys.path if not blocked(entry)]
        importlib.invalidate_caches()
        verify()
    except Exception as error:
        # Python normally ignores exceptions raised by sitecustomize.
        raise SystemExit("APLAD isolation failed: " + str(error)) from error
