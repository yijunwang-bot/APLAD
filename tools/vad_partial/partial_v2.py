"""Opt-in VAD D/M supervision. No optimizer or training launch in this module."""
from contextlib import ExitStack
from unittest.mock import patch

import torch

from aplad.partial.training import task_losses


def install_inputs(plan, annotation_files):
    """Install before building a training dataset; include history AND candidates.

    Configure filter_empty_gt=False. Each manifest ID is a unique frame token;
    the caller expands purchased (log, anchor, task) entries to these frame IDs.
    Never install this hook in the process used for validation datasets.
    """
    from aplad.partial.training import replay_infos
    from mmcv.parallel import DataContainer
    from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import VADCustomNuScenesDataset as dataset
    native_load, native_vectors = dataset.load_annotations, dataset.vectormap_pipeline
    if getattr(dataset, '_partial_v2', False):
        raise RuntimeError('Use a fresh process for each training policy')

    def load(self, path):
        if self.test_mode or self.filter_empty_gt:
            raise ValueError('Use a training-only dataset with filter_empty_gt=False')
        if len(set(map(str, annotation_files))) != len(annotation_files):
            raise ValueError('Repeated annotation shard')
        rows = replay_infos(plan, [native_load(self, source) for source in annotation_files])
        for row in rows:
            tasks = plan.tasks(row['token'])
            if 'D' not in tasks:
                for key in ('gt_boxes', 'gt_names', 'gt_velocity', 'valid_flag', 'num_lidar_pts', 'num_radar_pts'):
                    if key in row:
                        row[key] = row[key][:0].copy()
            # Future agent labels are never purchased by this D/M protocol.
            for key in ('gt_agent_fut_trajs', 'gt_agent_fut_masks', 'gt_agent_fut_goal',
                        'gt_agent_lcf_feat', 'gt_agent_fut_yaw'):
                if key in row:
                    row[key] = row[key].copy() if 'D' in tasks else row[key][:0].copy()
                    row[key].fill(0)
        return rows

    def vectors(self, example, info):
        if 'M' in plan.tasks(info['sample_idx']):
            return native_vectors(self, example, info)
        example['map_gt_labels_3d'] = DataContainer(torch.empty(0, dtype=torch.long), cpu_only=False)
        example['map_gt_bboxes_3d'] = DataContainer(None, cpu_only=True)
        return example

    dataset.load_annotations, dataset.vectormap_pipeline = load, vectors
    dataset._partial_v2 = True


def install_head(plan, audit_callback):
    """Install the opt-in loss and explicit empty-target compatibility handling."""
    from mmcv.runner import force_fp32
    from projects.mmdet3d_plugin.VAD.VAD_head import VADHead
    from supervision import _planning, _empty_regression_forward
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        raise RuntimeError('Mixed empty-rank DDP requires a separately tested collective schedule')
    if getattr(VADHead, '_partial_labels_active', False):
        raise RuntimeError('Do not mix legacy and v2 loss hooks')
    native_target = VADHead._get_target_single

    def target(self, cls, box, labels, boxes, attrs, ignored=None):
        if len(labels):
            return native_target(self, cls, box, labels, boxes, attrs, ignored)
        n = len(box)
        ids = torch.arange(n, device=box.device)
        trajectory = box.new_zeros((n, self.fut_ts * 2))
        return (labels.new_full((n,), self.num_classes), box.new_ones(n),
                box.new_zeros((n, boxes.shape[-1])), torch.zeros_like(box),
                trajectory, torch.zeros_like(trajectory), box.new_zeros((n, self.fut_ts)), ids[:0], ids)

    @force_fp32(apply_to=('preds_dicts',))
    def forward(self, gt_bboxes_list, gt_labels_list, map_gt_bboxes_list,
                map_gt_labels_list, preds_dicts, ego_fut_gt, ego_fut_masks,
                ego_fut_cmd, gt_attr_labels, gt_bboxes_ignore=None,
                map_gt_bboxes_ignore=None, img_metas=None):
        if gt_bboxes_ignore is not None or map_gt_bboxes_ignore is not None:
            raise ValueError('Ignore labels require a separately audited adapter')
        if any(preds_dicts.get(k) is not None for k in ('enc_cls_scores', 'map_enc_cls_scores')):
            raise ValueError('Only VAD-Tiny without encoder supervision is supported')
        with patch.object(self.loss_bbox, 'forward',
                          _empty_regression_forward(self.loss_bbox.forward)):
            result, audit = losses(self, plan, [m['sample_idx'] for m in img_metas],
                preds_dicts, gt_bboxes_list, gt_labels_list, map_gt_bboxes_list,
                map_gt_labels_list, ego_fut_gt, ego_fut_masks, ego_fut_cmd, _planning)
        audit_callback(audit)
        return result

    VADHead._get_target_single, VADHead.loss = target, forward
    VADHead._partial_labels_active = True


def losses(head, plan, tokens, pred, boxes, labels, maps, map_labels,
           ego_gt, ego_mask, command, planning_callback):
    """Use native batch loss_single/map_loss_single on purchased subsets only.

    Motion GT is not a purchased task here. If a study needs common motion
    supervision it must supply a separately audited common-label path.
    """
    def choose(key, ids):
        return pred[key][:, ids]

    def detection(ids):
        # Select before accessing any hidden label or constructing targets.
        lab = [labels[i].long() for i in ids]
        dev = pred['all_bbox_preds'].device
        gt = [torch.cat((boxes[i].gravity_center, boxes[i].tensor[:, 3:]), -1).to(dev) for i in ids]
        attrs = [b.new_zeros((len(b), head.fut_ts * 3)) for b in gt]
        out = {}
        with ExitStack() as stack:
            for criterion in (head.loss_traj, head.loss_traj_cls):
                stack.enter_context(patch.object(criterion, 'forward',
                    lambda p, *a, **kw: p.new_zeros(())))
            layers = len(pred['all_cls_scores'])
            for level in range(layers):
                cls, box, _, _ = head.loss_single(
                    choose('all_cls_scores', ids)[level], choose('all_bbox_preds', ids)[level],
                    choose('all_traj_preds', ids)[level], choose('all_traj_cls_scores', ids)[level],
                    gt, lab, attrs)
                prefix = '' if level == layers - 1 else 'd%d.' % level
                out[prefix + 'loss_cls'], out[prefix + 'loss_bbox'] = cls, box
        return out

    def mapping(ids):
        dev = pred['map_all_cls_scores'].device
        lab = [map_labels[i].to(device=dev, dtype=torch.long) for i in ids]
        gt, shifted = [], []
        name = 'shift_fixed_num_sampled_points'
        if head.map_gt_shift_pts_pattern != 'v0':
            name += '_' + head.map_gt_shift_pts_pattern
        for i, target in zip(ids, lab):
            if len(target):
                gt.append(maps[i].bbox.to(dev))
                shifted.append(getattr(maps[i], name).to(dev))
            else:
                gt.append(pred['map_all_bbox_preds'].new_zeros((0, 4)))
                shifted.append(pred['map_all_pts_preds'].new_zeros((0, 1, head.map_num_pts_per_gt_vec, 2)))
        out = {}
        layers = len(pred['map_all_cls_scores'])
        for level in range(layers):
            terms = head.map_loss_single(choose('map_all_cls_scores', ids)[level],
                choose('map_all_bbox_preds', ids)[level], choose('map_all_pts_preds', ids)[level],
                gt, lab, shifted)
            prefix = '' if level == layers - 1 else 'd%d.' % level
            out.update((prefix + 'loss_map_' + key, value)
                       for key, value in zip(('cls', 'bbox', 'iou', 'pts', 'dir'), terms))
        return out

    def planning(ids):
        return planning_callback(head, pred, ego_gt, ego_mask, command)

    return task_losses(plan, tokens, planning, detection, mapping)
