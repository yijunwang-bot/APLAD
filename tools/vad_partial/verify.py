"""Check native B=1 against multi-scene batching before a full run."""
import copy
import os
from pathlib import Path
import torch
from mmcv.parallel import DataContainer, scatter

import experiment as ex
import batch_attention
import exact_loader
import gates
import supervision


def unwrap(rows):
    batch = exact_loader._collate_on_one_gpu(rows)
    if torch.cuda.is_available():
        return scatter(batch, [0])[0]
    return {k: v.data[0] if isinstance(v, DataContainer) else v for k, v in batch.items()}


@torch.no_grad()
def predict(model, rows):
    data = unwrap(rows)
    img = data["img"]
    model.eval()
    prev = model.obtain_history_bev(img[:, :-1], copy.deepcopy(data["img_metas"]))
    model.eval()
    metas = [m[img.size(1)-1] for m in data["img_metas"]]
    features = model.extract_feat(img=img[:, -1], img_metas=metas)
    pred = model.pts_bbox_head(features, metas, prev, ego_his_trajs=data["ego_his_trajs"],
                               ego_lcf_feat=data["ego_lcf_feat"])
    tensors = {k: pred[k].transpose(0, 1) for k in supervision.DECODER_RESULTS}
    tensors.update(history=prev, ego=pred["ego_fut_preds"])
    return {k: v.detach().cpu().clone() for k, v in tensors.items()}


def main():
    ex.setup()
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    if not cuda:
        torch.set_num_threads(6)
    spec = ex.manifest("m0")
    cfg = ex.config("m0")
    gates.install_inputs("full", spec)
    os.environ["TRACE_PATH"] = "checks/smoke_trace_" + device + ".jsonl"
    supervision.install("full", spec)
    ds = ex.dataset_for("m0", cfg, spec)
    selected = []
    for i, frame in enumerate(ds.data_infos):
        if frame["frame_idx"] >= 4 and (not selected or frame["scene_token"] != ds.data_infos[selected[0]]["scene_token"]):
            selected.append(i)
            if len(selected) == 2:
                break
    assert len(selected) == 2
    rows = [ds[i] for i in selected]
    tokens = [ds.data_infos[i]["token"] for i in selected]
    model = ex.model_for(cfg).to(device)
    model.use_grid_mask = False
    singles = [predict(model, [r]) for r in rows]
    batch_attention.install()
    errors = {}
    for name, indices in [("paired", [0, 1]), ("reversed", [1, 0])]:
        pred = predict(model, [rows[i] for i in indices])
        errors[name] = {}
        for key, actual in pred.items():
            expected = torch.cat([singles[i][key] for i in indices])
            errors[name][key] = (actual - expected).abs().max().item()
            print(name, key, errors[name][key])
            torch.testing.assert_close(actual, expected, atol=5e-4, rtol=1e-4)
    model.eval()
    loss = model(return_loss=True, **unwrap(rows))
    total = sum(loss.values())
    assert torch.isfinite(total)
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    result = dict(device=torch.cuda.get_device_name() if cuda else device, tokens=tokens, errors=errors,
                  losses={k: v.item() for k, v in loss.items()}, gradient_tensors=len(grads),
                  data=spec["audit"]["sha256"], init=ex.INITIAL,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None)
    ex.write(Path("checks/verify.json" if cuda else "checks/verify_cpu.json"), result)
    print("Verified", result)


if __name__ == "__main__":
    main()
