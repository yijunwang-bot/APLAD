"""CPU loss-boundary test on a fixed synthetic decoder output, no model fitting."""
import os
from pathlib import Path

import experiment as ex
import supervision
import torch
from unittest.mock import patch


def main():
    ex.setup()
    spec = ex.read(Path("inputs/update.json"))
    token = next(iter(spec["samples"]))
    os.environ["TRACE_PATH"] = "checks/masks.jsonl"
    supervision.install("plan", spec)
    head = ex.build_model(ex.config("update").model).pts_bbox_head
    b, q, v, h, m = 1, 16, head.map_num_vec, head.fut_ts, head.fut_mode
    preds = dict(all_cls_scores=torch.randn(3,b,q,10), all_bbox_preds=torch.randn(3,b,q,10),
                 all_traj_preds=torch.randn(3,b,q,m,2*h), all_traj_cls_scores=torch.randn(3,b,q,m),
                 map_all_cls_scores=torch.randn(3,b,v,head.map_cls_out_channels),
                 map_all_bbox_preds=torch.rand(3,b,v,4), map_all_pts_preds=torch.rand(3,b,v,20,2),
                 ego_fut_preds=torch.rand(b,3,h,2))
    ego = torch.rand(b,1,h,2)
    mask = torch.ones(b,1,1,h)
    command = torch.tensor([[[[0.,0.,1.]]]])

    def run(det, mapping):
        p = {k: t.clone().requires_grad_() for k,t in preds.items()}
        losses = head.loss([det], [det], [mapping], [mapping], p, ego, mask,
                           command, [det], img_metas=[dict(sample_idx=token)])
        assert set(losses) == {"loss_plan_reg", "loss_plan_col", "loss_plan_bound", "loss_plan_dir"}
        loss = sum(losses.values())
        assert torch.isfinite(loss)
        loss.backward()
        grads = {k: t.grad for k,t in p.items() if t.grad is not None}
        assert grads["ego_fut_preds"].abs().sum() > 0
        assert all(torch.isfinite(t).all() for t in grads.values())
        return loss.detach(), grads

    with patch.object(supervision, "_objects", side_effect=AssertionError("disabled objects called")), \
         patch.object(supervision, "_maps", side_effect=AssertionError("disabled maps called")):
        loss, grads = run(None, None)
        for det, mapping in [(torch.randn(4,9), None), (None, torch.randn(7,20,2))]:
            changed, actual = run(det, mapping)
            assert torch.equal(changed, loss) and set(actual) == set(grads)
            assert all(torch.equal(actual[k], t) for k,t in grads.items())
    report = dict(token=token, synthetic_outputs=True, loss=float(loss),
                  checked_gradients=sorted(grads), max_diff=0, direct_aux_calls=0)
    ex.write(Path("checks/hidden_labels.json"), report)
    print(report)


if __name__ == "__main__":
    main()
