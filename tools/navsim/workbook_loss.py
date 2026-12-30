"""Visible-sub-batch dispatch; native task weights and denominators unchanged."""
import torch
import torch.nn.functional as F
from navsim.agents.transfuser.transfuser_loss import _agent_loss


def losses(prediction, targets, config):
    batch = len(targets)
    if not batch or prediction['trajectory'].shape[0] != batch:
        raise ValueError('Invalid batch')
    ids_d, ids_m = [], []
    for i, target in enumerate(targets):
        if set(target) - {'trajectory', 'agent_states', 'agent_labels', 'bev_semantic_map'}:
            raise ValueError('Undeclared supervision')
        if ('agent_states' in target) != ('agent_labels' in target):
            raise ValueError('Detection requires both states and labels')
        if 'agent_labels' in target:
            ids_d.append(i)
        if 'bev_semantic_map' in target:
            ids_m.append(i)
    result = {'loss_plan': config.trajectory_weight * F.l1_loss(prediction['trajectory'],
                        torch.stack([t['trajectory'] for t in targets]))}
    if ids_d:
        truth = {k: torch.stack([targets[i][k] for i in ids_d]) for k in ('agent_states', 'agent_labels')}
        pred = {k: prediction[k][ids_d] for k in truth}
        classification, box = _agent_loss(truth, pred, config)
        result.update(loss_cls=config.agent_class_weight * classification,
                      loss_bbox=config.agent_box_weight * box)
    if ids_m:
        truth = torch.stack([targets[i]['bev_semantic_map'] for i in ids_m]).long()
        result['loss_map'] = config.bev_semantic_weight * F.cross_entropy(prediction['bev_semantic_map'][ids_m], truth)
    return result, dict(P=batch, D=len(ids_d) or None, M=len(ids_m) or None)
