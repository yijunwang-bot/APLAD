"""Official split and window inventory only; never reads object annotations."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle

import yaml


def windows(rows, spec, non_overlap=False):
    history, future = spec['num_history_frames'], spec['num_future_frames']
    width, stride = history + future, spec['frame_interval']
    if min(history, future, stride) < 1 or spec.get('max_scenes') is not None:
        raise ValueError('Positive window sizes and an uncapped official filter are required')
    tokens = set(spec['tokens']) if spec.get('tokens') is not None else None
    result, rejected = [], []
    next_start = 0
    for start in range(0, len(rows)-width+1, stride):
        frame = rows[start+history-1]
        if spec['has_route'] and not frame['roadblock_ids']:
            continue
        if tokens is not None and frame['token'] not in tokens:
            continue
        window = rows[start:start+width]
        times = [r['timestamp'] for r in window]
        if any(not 400000 <= b-a <= 600000 for a,b in zip(times,times[1:])):
            rejected.append(frame['token'])
            continue
        if non_overlap and start < next_start:
            continue
        result.append(dict(anchor_token=frame['token'], start=start,
            window_tokens=[r['token'] for r in window], timestamps=times))
        next_start = start + width
    return result, rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--filter', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--non-overlap', action='store_true')
    args = parser.parse_args()
    spec = yaml.safe_load(args.filter.read_text())
    allowed = set(spec['log_names'])
    history, future = spec['num_history_frames'], spec['num_future_frames']
    width = history + future
    entries, excluded, rejected = [], [], []
    for path in sorted(args.logs.glob('*.pkl')):
        if path.stem not in allowed:
            excluded.append(path.stem)
            continue
        with path.open('rb') as stream:
            rows = pickle.load(stream)
        anchors, bad_time = windows(rows, spec, args.non_overlap)
        anchors = [dict(anchor, log_name=path.stem) for anchor in anchors]
        rejected.extend(dict(log_name=path.stem, anchor_token=t) for t in bad_time)
        entries.append(dict(log_name=path.stem, raw_frames=len(rows), anchors=anchors))
    result = dict(status='inventory_not_frozen_training_pool',
        official_filter_sha=hashlib.sha256(args.filter.read_bytes()).hexdigest(),
        official_history=history, official_future=future, official_stride=spec['frame_interval'],
        inventory_stride=width if args.non_overlap else spec['frame_interval'],
        official_token_filter_applied=spec.get('tokens') is not None,
        official_token_count=len(spec['tokens']) if spec.get('tokens') is not None else None,
        non_overlap=args.non_overlap, rejected_bad_timestamps=rejected,
        excluded_non_train_logs=excluded, logs=entries,
        eligible_log_count=len(entries), anchor_count=sum(len(e['anchors']) for e in entries),
        sensor_and_map_eligibility_not_yet_audited=True, optimizer_updates=0)
    if not entries:
        raise ValueError('No official training logs present')
    args.out.write_text(json.dumps(result, indent=2))
    print('WORKBOOK_POOL_INVENTORY_DONE', result['eligible_log_count'], result['anchor_count'], 'excluded',len(excluded),flush=True)


if __name__ == '__main__':
    main()
