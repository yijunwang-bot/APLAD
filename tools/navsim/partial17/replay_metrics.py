"""Streaming open-loop validation for NAVSIM TransFuser, CPU or GPU."""

import torch


def _vehicles(pred, targets):
    """Greedy score-ordered matching within 2 m, sigmoid score >= 0.5."""
    logits = pred["agent_labels"].float().cpu()
    xy = pred["agent_states"][..., :2].float().cpu()
    truth = targets["agent_states"][..., :2].float().cpu()
    valid = targets["agent_labels"].bool().cpu()
    free = valid.clone()
    order = logits.argsort(dim=1, descending=True, stable=True)
    batch = torch.arange(len(xy))
    distances = (xy[batch[:, None], order, None] - truth[:, None]).square().sum(-1)
    keep = logits.gather(1, order) >= 0
    for slot in range(int(keep.sum(1).max())):
        d, idx = distances[:, slot].masked_fill(~free, float("inf")).min(1)
        matched = keep[:, slot] & (d <= 4)
        free[batch[matched], idx[matched]] = False
    return int(valid.sum() - free.sum()), int(keep.sum()), int(valid.sum())


class Validation:
    """Use a fresh accumulator and model.eval() for each validation pass."""

    def __init__(self, classes: int):
        if classes not in (4, 7):
            raise ValueError("Expected a four- or seven-class BEV head")
        self.classes = classes
        self.n = 0
        self.totals = torch.zeros(6, dtype=torch.float64)
        self.confusion = torch.zeros((classes, classes), dtype=torch.long)
        self.tp = self.n_pred = self.n_gt = 0

    @torch.no_grad()
    def update(self, features, pred, targets):
        xy = pred["trajectory"][..., :2].double()
        gt = targets["trajectory"][..., :2].double()
        if xy.shape != gt.shape or xy.shape[1:] != (8, 2) or not len(xy):
            raise ValueError("Expected paired nonempty 4 s trajectories at 2 Hz")
        seconds = torch.arange(1, 9, device=xy.device, dtype=xy.dtype) * 0.5
        cv = features["status_feature"][:, None, 4:6].double() * seconds[None, :, None]
        dist = (xy - gt).norm(dim=-1)
        cv_dist = (cv - gt).norm(dim=-1)
        # Distances are endpoint displacement from ego origin, not path length.
        values = torch.stack((
            dist.mean(1), dist[:, -1], cv_dist.mean(1), cv_dist[:, -1],
            xy[:, -1].norm(dim=1), gt[:, -1].norm(dim=1),
        )).sum(1).cpu()
        if not torch.isfinite(values).all():
            raise ValueError("Non-finite trajectory, target or ego velocity")

        logits = pred["bev_semantic_map"]
        labels = targets["bev_semantic_map"].long()
        if logits.shape[1] != self.classes or labels.shape != logits[:, 0].shape:
            raise ValueError("Unexpected BEV shape")
        ids = self.classes * labels + logits.argmax(1)
        counts = torch.bincount(ids.flatten().cpu(), minlength=self.classes**2)
        tp, n_pred, n_gt = _vehicles(pred, targets)
        self.confusion += counts.reshape_as(self.confusion)
        self.tp += tp
        self.n_pred += n_pred
        self.n_gt += n_gt
        self.totals += values
        self.n += len(xy)

    def result(self) -> dict:
        if not self.n:
            raise ValueError("Empty validation set")
        ade, fde, cv_ade, cv_fde, pred_dist, gt_dist = (self.totals / self.n).tolist()
        cm = self.confusion
        union = cm.sum(0) + cm.sum(1) - cm.diag()
        # Report only road, walkway and centerline, including errors to other classes.
        iou = cm.diag()[1:4].double() / union[1:4].clamp(min=1)
        return dict(
            n=self.n, ade=ade, fde=fde, cv_ade=cv_ade, cv_fde=cv_fde,
            pred_dist=pred_dist, gt_dist=gt_dist, miou=iou.mean().item(), iou=iou.tolist(),
            vehicles=dict(matched=self.tp, predicted=self.n_pred, actual=self.n_gt,
                          precision=self.tp / self.n_pred if self.n_pred else None,
                          recall=self.tp / self.n_gt if self.n_gt else None),
        )
