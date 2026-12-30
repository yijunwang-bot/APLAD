"""Per-frame task supervision on batched VAD-Tiny predictions."""

import json
import os
import zlib
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import torch
from mmcv.runner import force_fp32


DECODER_RESULTS = ("all_cls_scores", "all_bbox_preds", "all_traj_preds", "all_traj_cls_scores",
                   "map_all_cls_scores", "map_all_bbox_preds", "map_all_pts_preds")


def _planning(head, p, ego_gt, ego_mask, command):
    # PlanAgentDisLoss writes a 1e6 sentinel into rejected modes in place.
    # Preserve the unfiltered trajectories and their gradient path for motion.
    motion = p["all_traj_preds"][-1].clone()
    batch, n_agent = motion.shape[:2]
    return head.loss_planning(
        p["ego_fut_preds"], ego_gt.squeeze(1), ego_mask.squeeze(1).squeeze(1),
        command.squeeze(1).squeeze(1), p["map_all_pts_preds"][-1],
        p["map_all_cls_scores"][-1].sigmoid(), p["all_bbox_preds"][-1][..., :2],
        motion.reshape(batch, n_agent, head.fut_mode, head.fut_ts, 2),
        p["all_cls_scores"][-1].sigmoid(),
        p["all_traj_cls_scores"][-1].reshape(batch, n_agent, head.fut_mode).sigmoid())


def _empty_regression_forward(native_forward):
    def forward(pred, target, *args, **kwargs):
        if pred.shape != target.shape:
            raise ValueError("Regression shape mismatch: %s vs %s" % (pred.shape, target.shape))
        if target.numel() == 0:
            # Empty differentiable sum equals zero. Classification keeps all
            # verified negative examples and its own ordinary normalization.
            return pred.sum()
        return native_forward(pred, target, *args, **kwargs)
    return forward


def _objects(head, p, gt_boxes, labels, attrs, detection, motion):
    labels = [label.long() for label in labels]
    device = labels[0].device
    boxes = [torch.cat((b.gravity_center, b.tensor[:, 3:]), dim=1).to(device)
             for b in gt_boxes]
    if not motion:
        # The upstream joint target builder expects trajectory-shaped placeholders
        # even for detection-only supervision. Its matching never reads them.
        attrs = [b.new_zeros((len(b), head.fut_ts * 3)) for b in boxes]
    layers = len(p["all_cls_scores"])
    result = {}
    with ExitStack() as context:
        # Keep native matching, but never execute a disabled loss criterion.
        def inactive(pred, *args, **kwargs):
            return pred.new_zeros(())

        if not detection:
            for criterion in (head.loss_cls, head.loss_bbox):
                context.enter_context(patch.object(criterion, "forward", new=inactive))
        if not motion:
            for criterion in (head.loss_traj, head.loss_traj_cls):
                context.enter_context(patch.object(criterion, "forward", new=inactive))
        if len(labels[0]) == 0:
            if len(boxes[0]) != 0 or (motion and len(attrs[0]) != 0):
                raise ValueError("An empty label vector has nonempty aligned annotations")
            for criterion in (head.loss_bbox, head.loss_traj):
                context.enter_context(patch.object(
                    criterion, "forward", new=_empty_regression_forward(criterion.forward)))
        for level in range(layers) if detection else [layers - 1]:
            cls, box, traj, mode = head.loss_single(
                p["all_cls_scores"][level], p["all_bbox_preds"][level],
                p["all_traj_preds"][level], p["all_traj_cls_scores"][level],
                boxes, labels, attrs)
            if detection:
                prefix = "" if level == layers - 1 else "d%d." % level
                result[prefix + "loss_cls"] = cls
                result[prefix + "loss_bbox"] = box
            if motion and level == layers - 1:
                result.update(loss_traj=traj, loss_traj_cls=mode)
    return result


def _maps(head, p, vectors, labels, token):
    device = p["map_all_cls_scores"].device
    labels = [label.to(device=device, dtype=torch.long) for label in labels]
    vector = vectors[0]
    if len(labels[0]):
        pattern = head.map_gt_shift_pts_pattern
        property_name = "shift_fixed_num_sampled_points"
        if pattern != "v0":
            property_name += "_" + pattern
        box = vector.bbox.to(device)
        # Upstream shares NumPy's RNG between map ordering and the model's
        # GridMask. Isolate map-label randomness so all groups see the same masks.
        rng_state = np.random.get_state()
        try:
            np.random.seed(zlib.crc32(token.encode("utf-8")) & 0xffffffff)
            shifted = getattr(vector, property_name).to(device)
        finally:
            np.random.set_state(rng_state)
    else:
        # The VAD dataset geometry class asserts on empty vectors. A truly
        # annotated empty map is a valid negative for its classification head.
        box = p["map_all_bbox_preds"].new_zeros((0, 4))
        shifted = p["map_all_pts_preds"].new_zeros((0, 1, head.map_num_pts_per_gt_vec, 2))
    result = {}
    layers = len(p["map_all_cls_scores"])
    for level in range(layers):
        terms = head.map_loss_single(
            p["map_all_cls_scores"][level], p["map_all_bbox_preds"][level],
            p["map_all_pts_preds"][level], [box], labels, [shifted])
        prefix = "" if level == layers - 1 else "d%d." % level
        for name, value in zip(("cls", "bbox", "iou", "pts", "dir"), terms):
            result[prefix + "loss_map_" + name] = value
    return result


def install(group, manifest):
    """Install training-only hooks; neither the model nor its state dict changes."""
    from projects.mmdet3d_plugin.VAD.VAD_head import VADHead

    if group not in ("full", "plan", "random", "det", "map", "motion"):
        raise ValueError(group)
    if getattr(VADHead, "_partial_labels_active", False):
        raise RuntimeError("Start a fresh training process for each condition")
    trace = os.environ["TRACE_PATH"]
    samples = manifest["samples"]
    native_target = VADHead._get_target_single

    def object_targets(self, cls_score, bbox_pred, gt_labels, gt_bboxes, gt_attr_labels,
                       gt_bboxes_ignore=None):
        if len(gt_labels):
            return native_target(self, cls_score, bbox_pred, gt_labels, gt_bboxes,
                                 gt_attr_labels, gt_bboxes_ignore)
        # Upstream attempts reshape(0, -1). Return its intended all-background
        # target explicitly, only for a sample where object labels are available.
        count = len(bbox_pred)
        boxes = bbox_pred.new_zeros((count, gt_bboxes.shape[-1]))
        traj = bbox_pred.new_zeros((count, self.fut_ts * 2))
        ind = torch.arange(count, device=bbox_pred.device)
        return (gt_labels.new_full((count,), self.num_classes), bbox_pred.new_ones(count),
                boxes, torch.zeros_like(bbox_pred), traj, torch.zeros_like(traj),
                bbox_pred.new_zeros((count, self.fut_ts)), ind[:0], ind)

    def sample_loss(head, token, index, batch_size, pred, ego_gt, mask, command,
                    boxes, labels, vectors, map_labels, attrs):
        sample = samples[token]
        task = sample["random_task"] if group == "random" else group
        if task not in ("det", "motion", "map", "full", "plan"):
            raise ValueError(task)
        detection = task in ("det", "full")
        motion = task in ("motion", "full")
        mapping = task in ("map", "full")
        terms = _planning(head, pred, ego_gt, mask, command)
        used = ["ego_plan"]
        if detection or motion:
            terms.update(_objects(head, pred, [boxes[index]], [labels[index]],
                                  [attrs[index]] if motion else None, detection, motion))
            used.append("object_boxes_and_classes")
            if motion:
                used.append("agent_future_trajectories_and_masks")
        if mapping:
            terms.update(_maps(head, pred, [vectors[index]], [map_labels[index]], token))
            used.append("vector_map")
        row = dict(group=group, token=token, scene=sample["scene"], task=task,
                   labels_used=used, active_losses=sorted(terms),
                   batch_size=batch_size, batch_index=index)
        return terms, row

    @force_fp32(apply_to=("preds_dicts",))
    def explicit_loss(self, gt_bboxes_list, gt_labels_list, map_gt_bboxes_list,
                      map_gt_labels_list, preds_dicts, ego_fut_gt, ego_fut_masks,
                      ego_fut_cmd, gt_attr_labels, gt_bboxes_ignore=None,
                      map_gt_bboxes_ignore=None, img_metas=None):
        if gt_bboxes_ignore is not None or map_gt_bboxes_ignore is not None:
            raise ValueError("Expected VAD-Tiny without ignore lists")
        if any(preds_dicts.get(k) is not None for k in ("enc_cls_scores", "map_enc_cls_scores")):
            raise ValueError("Encoder supervision is outside this VAD-Tiny configuration")
        batch_size = len(img_metas)
        if (not batch_size or preds_dicts["ego_fut_preds"].size(0) != batch_size
                or any(preds_dicts[key].size(1) != batch_size for key in DECODER_RESULTS)):
            raise ValueError("VAD prediction dimensions do not match batch metadata")
        totals = {}
        audit = []
        for i, meta in enumerate(img_metas):
            sl = slice(i, i + 1)
            pred = {name: preds_dicts[name][:, sl] for name in DECODER_RESULTS}
            pred["ego_fut_preds"] = preds_dicts["ego_fut_preds"][sl]
            terms, row = sample_loss(
                self, meta["sample_idx"], i, batch_size, pred, ego_fut_gt[sl],
                ego_fut_masks[sl], ego_fut_cmd[sl], gt_bboxes_list, gt_labels_list,
                map_gt_bboxes_list, map_gt_labels_list, gt_attr_labels)
            for name, value in terms.items():
                totals[name] = totals[name] + value if name in totals else value
            audit.append(json.dumps(row, sort_keys=True))
        with open(trace, "a", encoding="utf-8") as dst:
            dst.write("\n".join(audit) + "\n")
        # Missing supervision contributes zero. Every group has the same
        # denominator, including a smaller last batch and all mixed-task batches.
        return {name: total / batch_size for name, total in totals.items()}

    VADHead._get_target_single = object_targets
    VADHead.loss = explicit_loss
    VADHead._partial_labels_active = True
