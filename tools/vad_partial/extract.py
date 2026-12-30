"""Extract trainval keyframe sensors, never mini or the unlabeled test split."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import shutil
import tarfile

SOURCE = Path("/data_NAS/datasets/nuscenes")
ROOT = Path("data/nuscenes")
SENSORS = {"CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_FRONT_LEFT", "CAM_BACK",
           "CAM_BACK_LEFT", "CAM_BACK_RIGHT", "LIDAR_TOP"}


def unpack(path):
    done = Path("checks") / (path.name + ".json")
    if done.exists():
        return json.loads(done.read_text())
    count = size = 0
    with tarfile.open(str(path), mode="r|gz", bufsize=2**20) as archive:
        for member in archive:
            parts = Path(member.name).parts
            if len(parts) != 3 or parts[0] != "samples" or parts[1] not in SENSORS:
                continue
            if not member.isfile() or not 0 < member.size < 16*2**20:
                raise ValueError(member.name)
            target = ROOT.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                tmp = target.with_suffix(".part")
                with archive.extractfile(member) as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 2**20)
                if tmp.stat().st_size != member.size:
                    raise IOError(member.name)
                tmp.replace(target)
            if target.stat().st_size != member.size:
                raise IOError(member.name)
            count += 1
            size += member.size
            if count % 5000 == 0:
                print(path.name, count, flush=True)
    result = dict(file=path.name, files=count, bytes=size)
    assert count > 0
    done.write_text(json.dumps(result))
    print(result, flush=True)
    return result


if __name__ == "__main__":
    files = sorted(SOURCE.glob("v1.0-trainval[0-9][0-9]_blobs.t*"))
    assert len(files) == 10 and shutil.disk_usage(ROOT).free > 150*2**30
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(unpack, files))
    counts = {s: len(list((ROOT/"samples"/s).iterdir())) for s in SENSORS}
    print(counts, flush=True)
    assert set(counts.values()) == {34149}
    Path("checks/sensors.json").write_text(json.dumps(counts, indent=2))
