"""Repeated training on four examples only; never use this weight for selection."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import default_collate

from cold_start import settings, save_json
from diagnose_training import validate, read, loss
from partial_training import load_model, data, metrics
from training import _loader


def main():
    parser = argparse.ArgumentParser()
    for k in ("m0", "d1", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    protocol = validate(args)
    cfg, sampling = settings()
    model = load_model(args.m0 / "M0.pt", cfg, sampling)
    ids = protocol["order"][:4]
    samples = [data(args.d1, i) for i in ids]
    x, gt = default_collate(samples)
    labels = [y for _, y in samples]
    val = _loader(args.m0, read(args.m0 / "manifest.json"), "val", 7)
    trace = {}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    torch.manual_seed(protocol["seed"])
    for step in range(41):
        if step in (0, 10, 40):
            tr = metrics(model, [(x, gt)])
            va = metrics(model, val)
            trace[step] = dict(train4=tr, val=va)
            print(step, tr["ade_m"], va["ade_m"], tr["miou"], va["miou"], flush=True)
            save_json(args.out / "sanity.json", dict(indices=ids, trace=trace))
        if step == 40:
            break
        model.train()
        opt.zero_grad(set_to_none=True)
        error = loss(model(x), labels, cfg, "F_repeat")
        error.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()


if __name__ == "__main__":
    main()
