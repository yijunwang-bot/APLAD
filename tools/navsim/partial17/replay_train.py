"""Single-GPU, cumulative D02 TransFuser updates. Each pass sees every eligible row once."""
import argparse
import gzip
import json
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
from unittest.mock import patch

import numpy as np
from scipy.optimize import linear_sum_assignment
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
from navsim.agents.transfuser.transfuser_config import TransfuserConfig
from navsim.agents.transfuser.transfuser_loss import _get_ce_cost, _get_l1_cost, transfuser_loss
from navsim.agents.transfuser.transfuser_model import TransfuserModel
from replay_plan import digest, order_for
from replay_metrics import Validation
from permissions import permission, visible, counts


ANCHOR = "b8eedb74174d365705849d76ca4f9fbfab9d4078fb112e39ceaa9a84a064c59f"
ARMS = ("R", "D", "M")


class Cache(Dataset):
    """Only use the trusted, read-only NAVSIM frame-1 cache."""

    def __init__(self, plan, split, arm, seed=42):
        self.root = Path(plan["cache"])
        self.rows = plan[split]
        self.arm, self.split, self.seed = arm, split, seed

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        log, token, step = self.rows[idx]
        folder = self.root / log / token
        with gzip.open(folder / "transfuser_feature.gz", "rb") as f:
            x = pickle.load(f)
        with gzip.open(folder / "transfuser_target.gz", "rb") as f:
            y = pickle.load(f)
        y = visible(y, permission(self.arm, self.rows[idx], self.split, self.seed))
        return x, y


def pack(items):
    xs, ys = zip(*items)
    x = {k: torch.stack([row[k] for row in xs]) for k in xs[0]}
    y = {"trajectory": torch.stack([row["trajectory"] for row in ys]).float()}
    aux = {}
    for task, keys in (("D", ("agent_states", "agent_labels")), ("M", ("bev_semantic_map",))):
        ids = [i for i, row in enumerate(ys) if keys[0] in row]
        aux[task] = ids
        for k in keys:
            if ids:
                y[k] = torch.stack([ys[i][k] for i in ids])
    return x, y, aux



def loader(data, order, args, batch):
    chunks = [order[i:i+batch] for i in range(0, len(order), batch)]
    # A final singleton would have the weight of a whole optimizer step.
    if len(chunks) > 1 and len(chunks[-1]) < batch / 2:
        pair = list(chunks[-2]) + list(chunks[-1])
        mid = len(pair) // 2
        chunks[-2:] = [pair[:mid], pair[mid:]]
    return DataLoader(data, batch_sampler=chunks, num_workers=args.workers,
                      prefetch_factor=1 if args.workers else None, pin_memory=False,
                      generator=torch.Generator().manual_seed(args.seed), collate_fn=pack)


def cuda(tensors):
    return {k: v.cuda(non_blocking=True) for k, v in tensors.items()}


def model_from_anchor(path, cfg):
    if digest(path) != ANCHOR:
        raise ValueError("unexpected anchor")
    factory = timm.create_model

    def offline(*args, **kw):
        return factory(*args, **dict(kw, pretrained=False))

    with patch.object(timm, "create_model", side_effect=offline):
        model = TransfuserModel(TrajectorySampling(time_horizon=4., interval_length=.5), cfg)
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    prefix = "agent._transfuser_model."
    state = {k.removeprefix(prefix): v for k, v in ckpt["state_dict"].items()}
    model.load_state_dict(state, strict=True)
    return model.cuda()


def loss_for(pred, y, aux, cfg, arm):
    """Each visible task uses its native loss, scaled by visible batch fraction."""
    b = len(y["trajectory"])
    loss = cfg.trajectory_weight * F.l1_loss(pred["trajectory"].float(), y["trajectory"])
    if aux["D"]:
        idx = torch.tensor(aux["D"], device=y["trajectory"].device)
        logits = pred["agent_labels"].index_select(0, idx).float()
        states = pred["agent_states"].index_select(0, idx).float()
        valid, truth = y["agent_labels"].bool(), y["agent_states"].float()
        if cfg.latent or logits.shape != valid.shape:
            raise ValueError("requires frame-1 non-latent equal slot count")
        cost = cfg.agent_class_weight * _get_ce_cost(valid, logits) + cfg.agent_box_weight * _get_l1_cost(truth, states, valid)
        cols = np.stack([linear_sum_assignment(m)[1] for m in cost.detach().cpu().numpy()])
        cols = torch.as_tensor(cols, device=states.device)
        truth = truth.gather(1, cols[..., None].expand_as(truth))
        keep = valid.gather(1, cols).float()
        cls = F.binary_cross_entropy_with_logits(logits, keep)
        box = ((states - truth).abs().sum(-1) * keep).sum() / keep.sum().clamp_min(1)
        loss = loss + (len(aux["D"]) / b) * (cfg.agent_class_weight * cls + cfg.agent_box_weight * box)
    if aux["M"]:
        idx = torch.tensor(aux["M"], device=y["trajectory"].device)
        bev = F.cross_entropy(pred["bev_semantic_map"].index_select(0, idx).float(), y["bev_semantic_map"].long())
        loss = loss + (len(aux["M"]) / b) * cfg.bev_semantic_weight * bev
    return loss


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


@torch.inference_mode()
def evaluate(model, data, cfg, args):
    model.eval()
    scores = Validation(cfg.num_bev_classes)
    start = time.monotonic()
    for i, (x, y, _) in enumerate(loader(data, range(len(data)), args, args.batch), 1):
        x = cuda(x)
        scores.update(x, model(x), cuda(y))
        if i % 100 == 0:
            print("val", scores.n, round(time.monotonic() - start, 1))
    if scores.n != len(data):
        raise ValueError("incomplete validation")
    return dict(**scores.result(), seconds=time.monotonic() - start)


def train_pass(args, model, opt, data, cfg, step, count, batch, probe=False):
    model.train()
    order = order_for(count, args.seed, step)
    if probe:
        order = order[:batch * args.probe_steps]
    torch.manual_seed(args.seed + step)
    torch.cuda.reset_peak_memory_stats()
    seen = updates = 0
    labelled = dict(D=0, M=0)
    waiting = total = 0.
    start = prev = time.monotonic()
    stable_start = None
    for i, (x, y, aux) in enumerate(loader(data, order, args, batch), 1):
        waiting += time.monotonic() - prev
        opt.zero_grad(set_to_none=True)
        x, y = cuda(x), cuda(y)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x)
        loss = loss_for(pred, y, aux, cfg, args.arm)
        if probe and i == 1:
            if any(len(v) != len(y["trajectory"]) for v in aux.values()):
                raise ValueError("run probe on F")
            native = transfuser_loss(y, {k: t.float() for k, t in pred.items()}, cfg)
            torch.testing.assert_close(loss, native, rtol=1e-5, atol=1e-5)
            print("loss/native", loss.item(), native.item())
            del native
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        size = len(y["trajectory"])
        seen += size
        for task in labelled:
            labelled[task] += len(aux[task])
        updates += 1
        total += loss.detach().item() * size
        if i == 4:
            torch.cuda.synchronize()
            stable_start = time.monotonic()
            warm_samples, warm_wait = seen, waiting
        if i == 1 or i % 100 == 0:
            print("train", step, i, seen, "of", len(order), "loss", round(total / seen, 5),
                  "samples/s", round(seen / (time.monotonic() - start), 2))
        prev = time.monotonic()
    torch.cuda.synchronize()
    end = time.monotonic()
    if seen != len(order) or (not probe and labelled != counts(data.rows[:count], args.arm, args.seed)):
        raise ValueError((seen, labelled, count))
    return dict(samples=seen, aux=labelled, updates=updates, loss=total / seen, batch=batch,
                seconds=end-start, samples_s=seen/(end-start), wait_seconds=waiting,
                stable_samples_s=(seen-warm_samples)/(end-stable_start) if stable_start else None,
                stable_wait_fraction=(waiting-warm_wait)/(end-stable_start) if stable_start else None,
                peak_GiB=torch.cuda.max_memory_allocated() / 2**30)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--anchor", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--probe", nargs="+", type=int)
    p.add_argument("--probe-steps", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if (Path(sys.prefix).name != "APL_wyj" or torch.cuda.device_count() != 1 or
            not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError("requires APL_wyj and one BF16-capable GPU")
    print("pid", os.getpid(), sys.executable, os.environ["CUDA_VISIBLE_DEVICES"],
          torch.cuda.get_device_name(), torch.__version__, args)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cfg = TransfuserConfig()
    plan = json.loads(args.plan.read_text())
    if (len(plan["sizes"]) != 18 or plan["sizes"][-1] != len(plan["train"]) or
            not plan["val"] or plan["sizes"][0] != 20000):
        raise ValueError("incomplete plan")
    train = Cache(plan, "train", args.arm, args.seed)
    val = Cache(plan, "val", args.arm, args.seed)
    model = model_from_anchor(args.anchor, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True)

    if args.probe:
        for batch in args.probe:
            print("probe", train_pass(args, model, opt, train, cfg, 1, plan["sizes"][1], batch, True))
        return

    run = args.out / args.arm
    run.mkdir(parents=True, exist_ok=args.resume)
    signature = dict(permissions=counts(plan["train"], args.arm, args.seed), arm=args.arm, anchor=ANCHOR, plan=digest(args.plan), batch=args.batch,
                     seed=args.seed, lr=args.lr, code={f.name: digest(f)
                     for f in Path(__file__).parent.glob("*.py")})
    record = dict(signature=signature, pid=os.getpid(), executable=sys.executable,
                  device=os.environ["CUDA_VISIBLE_DEVICES"], workers=args.workers,
                  torch=str(torch.__version__), cwd=os.getcwd())
    latest = run / "latest.pt"
    done = 0
    if args.resume:
        if signature != json.loads((run / "run.json").read_text())["signature"]:
            raise ValueError("resume settings changed")
        if latest.exists():
            state = torch.load(latest, map_location="cpu", weights_only=True)
            if state["signature"] != signature:
                raise ValueError("wrong checkpoint")
            model.load_state_dict(state["model"], strict=True)
            opt.load_state_dict(state["optimizer"])
            done = state["round"]
            write_json(run / f"round_{done:02}.json", state["result"])
            del state
    write_json(run / "run.json", record)
    # One shared evaluation of the identical anchor suffices for all three arms.
    if args.arm == "D" and not done and not (run / "round_00.json").exists():
        base = evaluate(model, val, cfg, args)
        write_json(run / "round_00.json", dict(round=0, val=base))
        print("anchor val", base)
    for step in range(done + 1, 18):
        if shutil.disk_usage(run).free < 8 * 2**30:
            raise RuntimeError("low disk space, resume from last completed round")
        info = train_pass(args, model, opt, train, cfg, step, plan["sizes"][step], args.batch)
        print("pass", step, info)
        metrics = evaluate(model, val, cfg, args)
        result = dict(round=step, train=info, val=metrics)
        payload = dict(round=step, signature=signature, model=model.state_dict(),
                       optimizer=opt.state_dict(), result=result)
        tmp = run / "pending.pt"
        torch.save(payload, tmp)
        tmp.replace(latest)
        write_json(run / f"round_{step:02}.json", result)
        if step in (1, 5, 10, 15, 17):
            torch.save({k: v for k, v in payload.items() if k != "optimizer"}, tmp)
            tmp.replace(run / f"round_{step:02}.pt")
        print("completed", result)
    print("finished", args.arm, 17)


if __name__ == "__main__":
    main()
