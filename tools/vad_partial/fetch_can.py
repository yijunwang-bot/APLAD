"""Fetch the original nuScenes CAN bus archive on the training node."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.request
import zipfile

URL = "https://motional-nuscenes.s3.amazonaws.com/public/v1.0/can_bus.zip"
ETAG = "8a808d4b0cccf4d8141af63281809508-94"
SIZE = 780974697
CHUNK = 8 * 1024**2
DEST = Path("inputs/can_bus.zip")


def part(i):
    offset = CHUNK * i
    length = min(CHUNK, SIZE-offset)
    path = Path("inputs/can_parts") / str(i)
    for attempt in range(6):
        previous = path.stat().st_size if path.exists() else 0
        if previous == length:
            return path
        assert 0 <= previous < length
        end = offset+length-1
        req = urllib.request.Request(URL, headers={
            "Range": "bytes={}-{}".format(offset+previous, end), "If-Match": '"' + ETAG + '"'})
        try:
            with urllib.request.urlopen(req, timeout=45) as response:
                assert response.status == 206
                assert response.headers["Content-Range"] == "bytes {}-{}/{}".format(offset+previous,end,SIZE)
                with path.open("ab") as output:
                    shutil.copyfileobj(response, output, 128*1024)
            if path.stat().st_size == length:
                print("chunk", i, "verified length", length, flush=True)
                return path
        except OSError as exc:
            print(i, type(exc).__name__, exc, flush=True)
            time.sleep(2+attempt)
    raise IOError(str(path))


def main():
    Path("inputs/can_parts").mkdir(exist_ok=True)
    count = (SIZE+CHUNK-1)//CHUNK
    assert count == 94
    if not DEST.exists():
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            parts = list(pool.map(part, range(count)))
        md5 = hashlib.md5()
        stage = DEST.with_suffix(".incomplete")
        with stage.open("wb") as f:
            for path in parts:
                block = path.read_bytes()
                md5.update(hashlib.md5(block).digest())
                f.write(block)
        assert md5.hexdigest()+"-"+str(count) == ETAG
        stage.replace(DEST)
    with zipfile.ZipFile(DEST) as z:
        assert z.testzip() is None
        files = [p for p in z.namelist() if re.fullmatch(
            r"can_bus/scene-[0-9]{4}_(pose|steeranglefeedback)\.json", p)]
        assert len(set(files)) == len(files) and len(files) >= 1600
        z.extractall("data", files)
    print("CAN verified", len(files), flush=True)
    Path("checks/can.json").write_text(json.dumps({"etag": ETAG, "files": len(files)}))


if __name__ == "__main__":
    main()
