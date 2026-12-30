"""Shared, read-only decoded nuScenes pixels for the VAD-Tiny trainval runs.

Run `python -B io_cache.py prepare --root RUN` once in the training environment.
Call `io_cache.install(root)` before constructing the DataLoader in each trainer.
Only immutable pre-augmentation pixels are shared. Native stack/cast and all
subsequent transforms still run anew for each camera queue. Linux fork workers
inherit the read-only mapping and other trials map the same file-backed pages.
"""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil

import numpy as np


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _upstream():
    import cv2
    import mmcv
    from mmdet3d.datasets.pipelines import LoadMultiViewImageFromFiles

    cls = LoadMultiViewImageFromFiles
    signature = dict(mmcv=mmcv.__version__, cv2=cv2.__version__, numpy=np.__version__,
                     loader=hashlib.sha256(inspect.getsource(cls.__call__).encode()).hexdigest(),
                     flag=cls().color_type)
    return cls, signature


def _valid(root, meta, signature):
    if meta["upstream"] != signature or meta["train_sha256"] != _sha(root / "train.pkl"):
        raise ValueError("Image cache did not originate from the same loader and training inputs")
    shape = tuple(meta["shape"])
    paths = meta["filenames"]
    frames = json.loads((root / "audit.json").read_text())["count"]
    if (len(shape) != 4 or shape[0] != len(paths) or shape[0] != frames * 6 or shape[-1] != 3
            or len(set(paths)) != len(paths) or meta["dtype"] != "uint8"):
        raise ValueError("Invalid training image cache manifest")
    raw = root / "image_cache/pixels.bin"
    if raw.stat().st_size != int(np.prod(shape)):
        raise ValueError("Image cache is incomplete")
    return raw, shape


def _apply(native, loader, example, cached):
    # MMCV's native imread accepts an ndarray and returns it directly. Keep the
    # native loader's stacking, dtype conversion, strides, and all metadata.
    filenames = example["img_filename"]
    example["img_filename"] = cached
    try:
        result = native(loader, example)
    finally:
        example["img_filename"] = filenames
    result["filename"] = filenames
    result["img_filename"] = filenames
    return result


def prepare(root):
    import fcntl
    import mmcv
    root = Path(root).resolve()
    cache = root / "image_cache"
    cache.mkdir(exist_ok=True)
    cls, signature = _upstream()
    with (cache / "prepare.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        index = cache / "index.json"
        if index.exists():
            raw, shape = _valid(root, json.loads(index.read_text()), signature)
            print("Verified existing cache: {} bytes, {} images".format(raw.stat().st_size, shape[0]), flush=True)
            return
        source = root / "train.pkl"
        infos = mmcv.load(str(source))["infos"]
        groups = [[str(cam["data_path"]) for cam in frame["cams"].values()] for frame in infos]
        filenames = [p for paths in groups for p in paths]
        expected = json.loads(root.with_suffix(".json").read_text())["samples"]
        if (len(infos) != len(expected) or {x["token"] for x in infos} != set(expected)
                or any(len(paths) != 6 for paths in groups) or len(set(filenames)) != len(filenames)):
            raise ValueError("Expected all manifest samples with six unique camera paths")
        raw_loader = cls(to_float32=False)
        float_loader = cls(to_float32=True)
        temp = cache / "pixels.bin.partial"
        pixels = None
        for i, paths in enumerate(groups):
            # One native JPEG decode per image, including native color/channel settings.
            actual = raw_loader(dict(img_filename=paths))
            images = actual["img"]
            if len(images) != 6 or any(img.dtype != np.uint8 or img.shape != images[0].shape for img in images):
                raise ValueError("Unexpected native image layout")
            if pixels is None:
                shape = (len(filenames),) + tuple(images[0].shape)
                if len(shape) != 4 or shape[-1] != 3:
                    raise ValueError("Expected three-channel camera images")
                free = shutil.disk_usage(str(cache)).free
                if free + (temp.stat().st_size if temp.exists() else 0) < int(np.prod(shape)):
                    raise OSError("Insufficient disk space for decoded image cache")
                pixels = np.memmap(str(temp), mode="w+", dtype=np.uint8, shape=shape)
            start = i * 6
            for j, image in enumerate(images):
                slot = pixels[start + j]
                if slot.shape != image.shape:
                    raise ValueError("Camera shape changed at " + paths[j])
                slot[:] = image
                if not np.array_equal(slot, image):
                    raise ValueError("Pixel mismatch in " + paths[j])
            # Check the entire runtime loader contract on the first and last rig.
            if i in (0, len(groups) - 1):
                preview = _apply(cls.__call__, float_loader, dict(img_filename=paths), list(pixels[start:start + 6]))
                for observed, expected in zip(preview["img"], images):
                    if observed.dtype != np.float32 or not np.array_equal(observed, expected):
                        raise ValueError("Cached float32 loader disagrees with native pixels")
                if any(preview[k] != actual[k] for k in ("filename", "ori_shape", "img_shape", "pad_shape", "scale_factor")):
                    raise ValueError("Cached loader metadata differs")
            if (i + 1) % 50 == 0:
                print("Verified {} / {} camera rigs".format(i + 1, len(groups)), flush=True)
        pixels.flush()
        del pixels
        temp.replace(cache / "pixels.bin")
        files = [os.stat(p) for p in filenames]
        meta = dict(shape=shape, dtype="uint8", filenames=filenames, train_sha256=_sha(source), upstream=signature,
                    source_stats=[[s.st_size, s.st_mtime_ns] for s in files], verified_images=len(filenames))
        staged = cache / "index.json.partial"
        staged.write_text(json.dumps(meta), encoding="utf-8")
        staged.replace(index)
        print("Ready: {} byte-identical camera images, {} bytes".format(len(filenames), int(np.prod(shape))), flush=True)


def install(root):
    root = Path(root).resolve()
    cls, signature = _upstream()
    meta = json.loads((root / "image_cache/index.json").read_text())
    raw, shape = _valid(root, meta, signature)
    slots = {path: idx for idx, path in enumerate(meta["filenames"])}
    for path, expected in zip(meta["filenames"], meta["source_stats"]):
        stat = os.stat(path)
        if [stat.st_size, stat.st_mtime_ns] != expected:
            raise ValueError("Source changed since cache preparation: " + path)
    pixels = np.memmap(str(raw), mode="r", dtype=np.uint8, shape=shape)
    native = cls.__call__

    def load(self, example):
        paths = example["img_filename"]
        if self.color_type != signature["flag"] or not all(str(p) in slots for p in paths):
            return native(self, example)
        return _apply(native, self, example, [pixels[slots[str(p)]] for p in paths])

    cls.__call__ = load
    print("Using shared decoded camera cache {}".format(raw), flush=True)


def limits(workers, groups, prefetch):
    # One float32 queue contains 3 frames x 6 cameras x 3 channels.
    # 1600x900 is scaled by .4 then padded to the next multiple of 32.
    batch = 3 * 6 * 3 * 384 * 640 * 4
    result = dict(workers_per_group=workers, groups=groups, prefetch_factor=prefetch,
                  queued_image_bytes=groups * workers * prefetch * batch,
                  bytes_per_queue=batch, cpu_affinity=len(os.sched_getaffinity(0)),
                  shm_available_bytes=shutil.disk_usage("/dev/shm").free)
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            result["host_available_bytes"] = int(line.split()[1]) * 1024
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "limits"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--groups", type=int, default=6)
    parser.add_argument("--prefetch", type=int, default=2)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.root)
    else:
        limits(args.workers, args.groups, args.prefetch)
