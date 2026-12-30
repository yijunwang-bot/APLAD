"""Real-frame CPU check: hidden annotations cannot affect parameter gradients."""
import copy
import json
import os
from pathlib import Path
from unittest.mock import patch

import experiment as ex
import gates
import supervision
import torch
from mmdet.apis import set_random_seed
from verify import unwrap


def main():
    assert not torch.cuda.is_available()
    ex.setup()
    torch.set_num_threads(6)
    cfg = ex.config("m0")
    spec = ex.manifest("m0")
    os.environ["TRACE_PATH"] = "checks/plan_only.jsonl"
    gates.install_inputs("plan", spec)
    supervision.install("plan", spec)
    ds = ex.dataset_for("m0", cfg, spec)
    idx = 8
    token = ds.data_infos[idx]["token"]
    row = ds[idx]
    assert len(row["gt_labels_3d"].data) == 0 and not len(row["map_gt_labels_3d"].data)
    assert row["map_gt_bboxes_3d"].data is None and not len(row["gt_attr_labels"].data)
    model = ex.model_for(cfg)
    model.use_grid_mask = False
    initial = copy.deepcopy(model.state_dict())
    data = unwrap([row])

    def run(keys):
        model.load_state_dict(initial, strict=True)
        model.zero_grad(set_to_none=True)
        set_random_seed(42, deterministic=True)
        model.train()
        example = copy.deepcopy(data)
        # Poison only the unavailable arguments at the model input boundary.
        for key in keys:
            example[key] = [torch.full((3, 9), float("nan"))]
        losses = model(return_loss=True, **example)
        assert set(losses) == {"loss_plan_reg", "loss_plan_bound", "loss_plan_col", "loss_plan_dir"}
        total = sum(losses.values())
        assert torch.isfinite(total)
        total.backward()
        grads = {name:p.grad.detach().clone() for name,p in model.named_parameters() if p.grad is not None}
        assert grads and all(torch.isfinite(g).all() for g in grads.values())
        assert any(g.abs().max() > 0 for g in grads.values())
        return total.item(), grads

    with patch.object(supervision, "_objects", side_effect=AssertionError("objects called")), \
         patch.object(supervision, "_maps", side_effect=AssertionError("maps called")):
        base, grads = run(())
        print("Baseline", base, len(grads))
        results = {}
        for label, keys in [("det", ("gt_bboxes_3d", "gt_labels_3d", "gt_attr_labels")),
                            ("map", ("map_gt_bboxes_3d", "map_gt_labels_3d"))]:
            value, actual = run(keys)
            assert set(actual) == set(grads)
            diff = max((grads[k]-actual[k]).abs().max().item() for k in grads)
            results[label] = dict(loss_diff=abs(value-base), grad_diff=diff)
            print(label, results[label])
            assert value == base and diff == 0
    report = dict(token=token, device="cpu", init=ex.INITIAL, gradient_tensors=len(grads),
                  loss=base, auxiliary_calls=0, tests=results)
    ex.write(Path("checks/verify_hidden.json"), report)
    print("Hidden check passed", report)


if __name__ == "__main__":
    main()
