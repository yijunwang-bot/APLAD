"""Permission-first NAVSIM targets, using native geometry and task builders."""
import numpy as np
import torch
from navsim.common.dataclasses import Scene
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import convert_absolute_to_relative_se2_array
from nuplan.common.actor_state.state_representation import StateSE2


def static_config(config):
    config.bev_semantic_classes = {k: v for k, v in config.bev_semantic_classes.items()
                                   if v[0] in ('polygon', 'linestring')}
    if set(config.bev_semantic_classes) != {1, 2, 3}:
        raise ValueError('Static class IDs require an explicit migration')
    config.num_bev_classes = 4
    return config


def targets(frames, history, future, permission, builder, map_factory):
    if permission not in ('P', 'D', 'M', 'DM') or history < 1 or future < 1:
        raise ValueError('Invalid permission or horizon')
    if len(frames) != history + future:
        raise ValueError('Incomplete history/future window')
    config = builder._config
    if config.num_bev_classes != 4 or any(v[0] not in ('polygon', 'linestring')
                                        for v in config.bev_semantic_classes.values()):
        raise ValueError('Only the separately registered static-map baseline is legal')
    poses = np.stack([Scene._build_ego_status(row).ego_pose for row in frames[history-1:]])
    ego = StateSE2(*poses[0])
    result = {'trajectory': torch.tensor(convert_absolute_to_relative_se2_array(ego, poses[1:]))}
    anchor = frames[history-1]
    if 'D' in permission:
        states, labels = builder._compute_agent_targets(Scene._build_annotations(anchor))
        result.update(agent_states=states, agent_labels=labels)
    if 'M' in permission:
        # The validated config contains no box-rendering branches.
        result['bev_semantic_map'] = builder._compute_bev_semantic_map(
            None, map_factory(anchor['map_location']), ego)
    return result
