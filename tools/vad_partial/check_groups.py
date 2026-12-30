"""Audit all six input policies on trainval and exercise real mixed batches on CPU."""
import collections
import json
import os
from pathlib import Path
import sys

import experiment as ex
import batch_attention
import exact_loader
import gates
import supervision
import torch
from train import AUX, PLAN
from verify import unwrap


def check(group, cfg, spec):
    trace = Path("checks/policy_"+group+".jsonl")
    trace.write_text("")
    os.environ["TRACE_PATH"] = str(trace)
    gates.install_inputs(group, spec)
    supervision.install(group, spec)
    batch_attention.install()
    ds = ex.dataset_for("update", cfg, spec)
    tasks = {}
    order = list(exact_loader.build(ds, 3, 1).sampler)
    assert sorted(order) == list(range(2800))
    for idx in order:
        frame = ds.data_infos[idx]
        token = frame["token"]
        task = spec["samples"][token]["random_task"] if group == "random" else group
        tasks[token] = task
        if task in ("plan", "map"):
            assert len(frame["gt_boxes"]) == len(frame["gt_agent_fut_masks"]) == 0
        else:
            assert len(frame["gt_boxes"]) > 0
            if task == "det":
                assert not frame["gt_agent_fut_masks"].any() and not frame["gt_agent_fut_trajs"].any()
    # Use actual examples from distinct scenes in the random condition.
    rows, tokens, active = [], [], set()
    chosen = set()
    for idx in order:
        token = ds.data_infos[idx]["token"]
        task = tasks[token]
        if task in chosen:
            continue
        row = ds[idx]
        assert (row["map_gt_bboxes_3d"].data is not None) == (task in ("map","full"))
        assert len(row["gt_labels_3d"].data) == len(row["gt_attr_labels"].data)
        if task in ("map","plan"):
            assert not len(row["gt_labels_3d"].data)
        rows.append(row)
        tokens.append(token)
        chosen.add(task)
        active.update(AUX[task])
        if len(chosen) == len(set(tasks.values())):
            break
    ex.setup()
    torch.set_num_threads(4)
    model = ex.model_for(cfg)
    model.use_grid_mask = False
    model.train()
    terms = model(return_loss=True, **unwrap(rows))
    assert set(terms) == PLAN | active
    records = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [r["token"] for r in records] == tokens
    for r in records:
        assert set(r["active_losses"]) == PLAN | AUX[tasks[r["token"]]]
    total = sum(terms.values())
    assert torch.isfinite(total)
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    result = dict(counts=dict(collections.Counter(tasks.values())), tested=tokens,
                  grad_tensors=len(grads), active=sorted(terms))
    ex.write(Path("checks/policy_"+group+".json"), result)
    print("POLICY_OK", group, len(tokens), result["counts"], len(grads), flush=True)


def main():
    assert not torch.cuda.is_available()
    cfg = ex.config("update")
    cfg.model.pretrained = dict(img=str(ex.RESNET))
    spec = ex.manifest("update")
    for group in ex.GROUPS:
        pid = os.fork()
        if pid == 0:
            check(group, cfg, spec)
            sys.exit(0)
        _, status = os.waitpid(pid, 0)
        if status != 0:
            raise RuntimeError(group + " failed: " + str(status))
    print("ALL_POLICIES_OK")


if __name__ == "__main__":
    main()
