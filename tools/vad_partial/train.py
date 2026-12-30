"""Single-device VAD-Tiny training, one fresh process per condition."""
import argparse
import collections
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import experiment as ex
import batch_attention
import exact_loader
import gates
import io_cache
import supervision
import torch
from mmcv.parallel import MMDataParallel
from mmcv.runner import EpochBasedRunner, Hook, build_optimizer
from mmdet.apis import set_random_seed
from mmdet.utils import get_root_logger

PLAN = {"loss_plan_reg", "loss_plan_bound", "loss_plan_col", "loss_plan_dir"}
DET = {p + k for p in ("", "d0.", "d1.") for k in ("loss_cls", "loss_bbox")}
MOTION = {"loss_traj", "loss_traj_cls"}
MAP = {p + "loss_map_" + k for p in ("", "d0.", "d1.") for k in ("cls", "bbox", "iou", "pts", "dir")}
AUX = dict(full=DET | MOTION | MAP, plan=set(), det=DET, motion=MOTION, map=MAP)


def audit_trace(path, samples, group, tokens, batch):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["token"] for r in rows] == tokens and set(tokens) == set(samples)
    counts = collections.Counter()
    for i, row in enumerate(rows):
        sample = samples[row["token"]]
        task = sample["random_task"] if group == "random" else group
        assert row["group"] == group and row["scene"] == sample["scene"] and row["task"] == task
        assert set(row["active_losses"]) == PLAN | AUX[task]
        assert row["batch_index"] == i % batch and row["batch_size"] == min(batch, len(tokens)-i+i%batch)
        counts[task] += 1
    return dict(tasks=dict(counts), order=hashlib.sha256("\n".join(tokens).encode()).hexdigest())


class Audit(Hook):
    def __init__(self, out, protocol, spec, probe):
        self.out, self.protocol, self.spec, self.probe = out, protocol, spec, probe
        self.trace = Path(os.environ["TRACE_PATH"])

    def before_train_epoch(self, runner):
        loader = runner.data_loader
        set_random_seed(42 + runner.epoch, deterministic=True)
        loader.dataset.epoch = runner.epoch
        loader.sampler.set_epoch(runner.epoch)
        runner.model.module.set_epoch(runner.epoch)
        self.tokens = [loader.dataset.data_infos[i]["token"] for i in loader.sampler]
        assert len(set(self.tokens)) == len(self.tokens) == len(self.spec["samples"])
        self.trace.write_text("")
        self.timings = []
        torch.cuda.reset_peak_memory_stats()
        self.end = time.monotonic()

    def before_train_iter(self, runner):
        self.start = time.monotonic()

    def after_train_iter(self, runner):
        torch.cuda.synchronize()
        now = time.monotonic()
        batch = self.protocol["batch"]
        frames = min(batch, len(self.tokens)-runner.inner_iter*batch)
        assert runner.outputs["num_samples"] == frames
        row = dict(epoch=runner.epoch+1, step=runner.inner_iter+1, steps=len(runner.data_loader),
                   frames=frames, data_s=self.start-self.end, compute_s=now-self.start,
                   peak_mib=torch.cuda.max_memory_allocated()/2**20,
                   reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                   loss=float(runner.outputs["loss"].detach()), lr=runner.current_lr()[0])
        with (self.out/"timings.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        self.timings.append(row)
        self.end = now
        if self.probe and row["step"] == self.probe:
            result = self.stats()
            ex.write(self.out / "probe.json", result)
            print("Throughput verified", result)
            raise SystemExit(0)

    def stats(self):
        stable = self.timings[3:] or self.timings
        return dict(frames_per_s=sum(r["frames"] for r in stable)/sum(r["data_s"]+r["compute_s"] for r in stable),
                    mean_data_s=statistics.mean(r["data_s"] for r in stable),
                    mean_compute_s=statistics.mean(r["compute_s"] for r in stable),
                    last=self.timings[-1])

    def after_train_epoch(self, runner):
        n = runner.epoch + 1
        result = audit_trace(self.trace, self.spec["samples"], self.protocol["task"],
                             self.tokens, self.protocol["batch"])
        result.update(self.stats())
        assert len(self.timings) == len(runner.data_loader)
        assert all(torch.isfinite(t).all() for t in runner.model.module.state_dict().values())
        self.trace.replace(self.out / ("trace_%02d.jsonl" % n))
        runner.save_checkpoint(str(self.out), filename_tmpl="pending.pth", create_symlink=False)
        pending = self.out / "pending.pth"
        if n in ex.EPOCHS:
            result["sha256"] = ex.digest(pending)
            link = self.out / ("epoch_%d.pth" % n)
            staging = link.with_suffix(".link")
            if staging.exists():
                staging.unlink()
            os.link(pending, staging)
            staging.replace(link)
        ex.write(self.out / ("audit_%02d.json" % n), result)
        pending.replace(self.out / "resume.pth")
        ex.write(self.out/"progress.json", dict(epoch=n, stats=result))
        print("Epoch verified", n, result)


def run(args):
    ex.setup()
    split = "m0" if args.group == "m0" else "update"
    task = "full" if split == "m0" else args.group
    out = Path("probes")/args.probe_name if args.probe else ex.RUNS/args.group
    out.mkdir(exist_ok=True, parents=True)
    lock = (out/".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = ex.manifest(split)
    verify = ex.read(Path("checks/verify.json"))
    assert verify["data"] == ex.read(ex.INPUTS/"m0/audit.json")["sha256"]
    assert ex.read(Path("checks/maps.json"))["frames"] == 5613
    cfg = ex.config(split)
    checkpoint = None if split == "m0" else ex.PARENT
    if checkpoint:
        assert ex.read(ex.RUNS/"m0/progress.json")["epoch"] == 50
        assert ex.digest(checkpoint) == ex.read(ex.RUNS/"m0/audit_50.json")["sha256"]
        assert ex.read(ex.RUNS/"m0/protocol.json")["batch"] == args.batch
    cfg.optimizer.lr = 2.5e-5 * args.batch
    protocol = dict(group=args.group, task=task, batch=args.batch, lr=cfg.optimizer.lr,
                    epochs=50, seed=42, input_sha=spec["audit"]["sha256"],
                    manifest=ex.digest(ex.INPUTS/(split+".json")),
                    parent=ex.digest(checkpoint) if checkpoint else ex.INITIAL)
    if (out/"protocol.json").exists():
        assert ex.read(out/"protocol.json") == protocol
    ex.write(out/"protocol.json", protocol)
    print("START", sys.executable, os.getpid(), os.environ["CUDA_VISIBLE_DEVICES"],
          torch.cuda.get_device_name(), out, protocol)
    os.environ["TRACE_PATH"] = str(out/"active.jsonl")
    gates.install_inputs(task, spec)
    supervision.install(task, spec)
    batch_attention.install()
    if (ex.INPUTS/split/"image_cache/index.json").exists():
        io_cache.install(ex.INPUTS/split)
    ds = ex.dataset_for(split, cfg, spec)
    loader = exact_loader.build(ds, args.batch, args.workers)
    model = ex.model_for(cfg, checkpoint)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    optimizer = build_optimizer(model, cfg.optimizer)
    runner = EpochBasedRunner(model=model, optimizer=optimizer, work_dir=str(out.resolve()),
                              logger=get_root_logger(), max_epochs=50, meta=dict(protocol=protocol))
    runner.register_training_hooks(cfg.lr_config, cfg.optimizer_config, None,
                                   dict(interval=10, hooks=[dict(type="TextLoggerHook")]))
    runner.register_hook(Audit(out, protocol, spec, args.probe), priority="LOWEST")
    if (out/"resume.pth").exists():
        assert not args.probe
        runner.resume(str(out/"resume.pth"))
        assert runner.meta["protocol"] == protocol
        assert runner.iter == runner.epoch * len(loader)
        print("Resumed", runner.epoch, runner.iter)
    runner.run([loader], [("train", 1)])
    assert ex.read(out/"progress.json")["epoch"] == 50
    print("TRAIN_DONE", args.group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=("m0",)+ex.GROUPS, required=True)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--workers", default=6, type=int)
    parser.add_argument("--probe", type=int, default=0)
    parser.add_argument("--probe-name", default="test")
    run(parser.parse_args())
