"""Freeze a log-disjoint holdout from metadata, without inspecting annotations."""
import argparse
import hashlib
import json
from pathlib import Path


def choose(scenes, used, excluded_names):
    logs = {s['log_token'] for s in scenes
            if s['token'] in used or s['name'] in excluded_names}
    return sorted((s for s in scenes if s['token'] not in used
                   and s['name'] not in excluded_names and s['log_token'] not in logs),
                  key=lambda s: s['token'])


def main(root):
    from nuscenes.utils.splits import create_splits_scenes
    splits = create_splits_scenes()
    excluded = set(splits['mini_train'] + splits['mini_val'])
    sources = {}
    used = set()
    used_tokens = set()
    for split in ('m0', 'update', 'val'):
        path = root/'inputs'/(split+'.json')
        raw = path.read_bytes()
        spec = json.loads(raw)
        sources[split] = hashlib.sha256(raw).hexdigest()
        used.update(spec['scenes'])
        used_tokens.update(spec['samples'])
    meta = root/'data/nuscenes/v1.0-trainval'
    scenes = json.loads((meta/'scene.json').read_text())
    samples = json.loads((meta/'sample.json').read_text())
    selected = choose(scenes, used, excluded)
    assert selected
    ids = {s['token'] for s in selected}
    records = {s['token']: {'scene_token': s['scene_token'], 'timestamp': s['timestamp']}
               for s in samples if s['scene_token'] in ids}
    assert not (ids & used) and not (set(records) & used_tokens)
    protocol = dict(version=1, role='heldout_evaluation_only', selection='all eligible log-disjoint scenes',
                    sources=sources, excluded_mini=sorted(excluded),
                    scenes=[s['token'] for s in selected], names=[s['name'] for s in selected],
                    logs=sorted({s['log_token'] for s in selected}), samples=records,
                    checkpoint_epoch=50, groups=['plan','full','det','map','motion','random'],
                    no_training=True, no_tuning=True,
                    limitation='Original pool metadata was used for initialization; not an unseen external corpus.')
    path = root/'inputs/holdout_log_disjoint_20261225.json'
    raw = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False).encode()
    if path.exists():
        assert path.read_bytes() == raw, 'Refusing to replace frozen holdout'
    else:
        with path.open('xb') as stream:
            stream.write(raw)
    print(json.dumps(dict(path=str(path), scenes=len(selected), frames=len(records),
                          logs=len(protocol['logs']), sha256=hashlib.sha256(raw).hexdigest())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    main(parser.parse_args().root)
