"""APLAD incremental loss. Hidden targets never enter matching or cross entropy."""
import torch
import torch.nn.functional as F
from navsim.agents.transfuser.transfuser_loss import _agent_loss


def proportions(permissions):
    return {task: sum(task in label for label in permissions) / len(permissions)
            for task in ("D", "M")}


def visible(target, permission):
    if permission not in ("P", "D", "M", "DM"):
        raise ValueError("invalid task mask")
    result = {"trajectory": target["trajectory"]}
    if "D" in permission:
        result.update(agent_labels=target["agent_labels"], agent_states=target["agent_states"])
    if "M" in permission:
        result["bev_semantic_map"] = target["bev_semantic_map"]
    return result


def partial_loss(pred, targets, pi, cfg):
    """Divide per-sample task sums by batch size and *round* prevalence, not batch counts."""
    batch = len(targets)
    if batch != len(pred["trajectory"]) or not batch:
        raise ValueError("inconsistent batch")
    loss = cfg.trajectory_weight * F.l1_loss(pred["trajectory"],
                                             torch.stack([y["trajectory"] for y in targets]))
    det, maps = [], []
    for i, y in enumerate(targets):
        if "agent_labels" in y:
            # Per-scene normalization also preserves classification on an empty annotated scene.
            keys = ("agent_labels", "agent_states")
            cls, box = _agent_loss({k: y[k].unsqueeze(0) for k in keys},
                                   {k: pred[k][i:i+1] for k in keys}, cfg)
            det.append(cfg.agent_class_weight * cls + cfg.agent_box_weight * box)
        if "bev_semantic_map" in y:
            maps.append(i)
    if det:
        loss = loss + torch.stack(det).sum() / (batch * pi["D"])
    if maps:
        gt = torch.stack([targets[i]["bev_semantic_map"] for i in maps]).long()
        ce = F.cross_entropy(pred["bev_semantic_map"][maps], gt)
        loss = loss + cfg.bev_semantic_weight * ce * len(maps) / (batch * pi["M"])
    return loss
