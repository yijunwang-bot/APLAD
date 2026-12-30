"""Diagnostic only. At fixed M0, compare raw task gradients within shared blocks."""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from navsim.agents.transfuser.transfuser_loss import _agent_loss

from cold_start import settings, save_json
from diagnose_training import validate, batches
from partial_training import load_model


def dot(a, b):
    return sum(float((x * y).sum()) for x, y in zip(a, b)
               if x is not None and y is not None)


def measure(losses, params):
    grad = {k: torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
            for k, value in losses.items()}
    grad["det"] = [(x + y if x is not None and y is not None else x if y is None else y)
                   for x, y in zip(grad["cls"], grad["box"])]
    norms = {k: math.sqrt(dot(v, v)) for k, v in grad.items()}
    cosine = {k: dot(grad["plan"], v)/(norms["plan"]*norms[k]) if norms[k] else None
              for k, v in grad.items() if k != "plan"}
    return dict(norms=norms, cosine=cosine)


def main():
    parser = argparse.ArgumentParser()
    for k in ("m0", "d1", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    args = parser.parse_args()
    cfg, sampling = settings()
    protocol = validate(args)
    model = load_model(args.m0 / "M0.pt", cfg, sampling)
    model.train()
    # Preserve the M0 parameters. Training-mode BatchNorm uses batch statistics;
    # its running buffers in this disposable diagnostic copy are never exported.
    torch.manual_seed(protocol["seed"])
    report = []
    for i, (x, y) in enumerate(batches(args, protocol)):
        if i not in (0, 3, 6, 9):
            continue
        pred = model(x)
        terms = [_agent_loss({k: row[k][None] for k in ("agent_labels", "agent_states")},
                             {k: pred[k][j:j+1] for k in ("agent_labels", "agent_states")}, cfg)
                 for j, row in enumerate(y)]
        losses = dict(
            plan=cfg.trajectory_weight * F.l1_loss(pred["trajectory"], torch.stack([r["trajectory"] for r in y])),
            cls=cfg.agent_class_weight * torch.stack([v[0] for v in terms]).mean(),
            box=cfg.agent_box_weight * torch.stack([v[1] for v in terms]).mean(),
            map=cfg.bev_semantic_weight * F.cross_entropy(pred["bev_semantic_map"],
                                                          torch.stack([r["bev_semantic_map"] for r in y]).long()))
        item = {"batch": i+1}
        for name, module in [("decoder", model._tf_decoder), ("backbone", model._backbone)]:
            item[name] = measure(losses, [p for p in module.parameters() if p.requires_grad])
        report.append(item)
        print(item, flush=True)
        del losses, terms, pred
    save_json(args.out / "gradients.json", report)


if __name__ == "__main__":
    main()
