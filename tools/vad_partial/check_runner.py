"""CPU-only 3-frame/2-step integration test, discarded weights, no training result."""
import os
from pathlib import Path
import tempfile

import experiment as ex
import batch_attention
import exact_loader
import gates
import supervision
import torch
from mmcv.parallel import MMDataParallel
from mmcv.runner import EpochBasedRunner, build_optimizer
from mmdet.utils import get_root_logger
from train import Audit
from evaluate import unwrap


class CPUCheck(MMDataParallel):
    def train_step(self, data, optimizer, **kwargs):
        return self.module.train_step(unwrap(data), optimizer, **kwargs)


def main():
    assert not torch.cuda.is_available()
    ex.setup()
    torch.set_num_threads(4)
    cfg = ex.config("m0")
    spec = ex.manifest("m0")
    gates.install_inputs("full", spec)
    batch_attention.install()
    with tempfile.TemporaryDirectory(prefix="smoke_", dir="checks") as temp:
        out = Path(temp)
        os.environ["TRACE_PATH"] = str(out/"active.jsonl")
        supervision.install("full", spec)
        ds = ex.dataset_for("m0", cfg, spec)
        ds.data_infos = ds.data_infos[10:13]
        ds.flag = ds.flag[10:13]
        spec["samples"] = {r["token"]: spec["samples"][r["token"]] for r in ds.data_infos}
        loader = exact_loader.build(ds, 2, 1)
        model = ex.model_for(cfg)
        model.use_grid_mask = False
        wrapper = CPUCheck(model)
        protocol = dict(task="full", batch=2)
        def make_runner():
            optimizer = build_optimizer(wrapper, cfg.optimizer)
            return EpochBasedRunner(model=wrapper, optimizer=optimizer, work_dir=str(out.resolve()),
                              logger=get_root_logger(), max_epochs=1, meta=dict(protocol=protocol))
        runner = make_runner()
        runner.register_training_hooks(cfg.lr_config, cfg.optimizer_config, None, None)
        runner.register_hook(Audit(out, protocol, spec, 0), priority="LOWEST")
        # Only disable CUDA timing instrumentation in this CPU process.
        torch.cuda.reset_peak_memory_stats = torch.cuda.synchronize = lambda: None
        torch.cuda.max_memory_allocated = torch.cuda.max_memory_reserved = lambda: 0
        runner.run([loader], [("train", 1)])
        stats = ex.read(out/"audit_01.json")
        assert stats["last"]["frames"] == 1 and stats["last"]["step"] == 2
        state = {k: v.clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            for weight in model.parameters():
                weight.zero_()
        resumed = make_runner()
        resumed.resume(str(out/"resume.pth"), map_location="cpu")
        assert resumed.meta["protocol"] == protocol and resumed.epoch == 1 and resumed.iter == 2
        assert all(torch.equal(t, state[k]) for k,t in model.state_dict().items())
        assert len(resumed.optimizer.state) == len(runner.optimizer.state) > 0
        result = dict(frames=3, steps=2, last=1, reloaded=len(state),
                      optimizer_entries=len(resumed.optimizer.state), order=stats["order"])
        ex.write(Path("checks/runner_cpu.json"), result)
        print("RUNNER_OK", result)


if __name__ == "__main__":
    main()
