"""Keep source paths independent of the experiment working directory."""
import os
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
PROJECT = SCRIPTS.parents[1]
VAD = PROJECT / "external/models/vad"
PYTHONPATH = os.pathsep.join(map(str, (SCRIPTS / "isolation", SCRIPTS, PROJECT / "src", PROJECT, VAD)))
