"""Audit inventoried windows without using object or map-label contents."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle


def within(root, relative):
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError('Sensor path escapes the declared root')
    return candidate


def audit_window(anchor, rows, sensors, maps, history):
    window = rows[anchor['start']:anchor['start']+len(anchor['window_tokens'])]
    if [r['token'] for r in window] != anchor['window_tokens']:
        raise ValueError('Inventory/raw window mismatch')
    row = window[history-1]
    files = [within(sensors, row['cams'][cam]['data_path']) for cam in ('CAM_L0', 'CAM_F0', 'CAM_R0')]
    if not row['lidar_path']:
        return ['missing lidar path'], None
    files.append(within(sensors, row['lidar_path']))
    errors = ['missing/empty sensor: '+str(p) for p in files if not p.is_file() or p.stat().st_size == 0]
    city = row['map_location']
    if city not in ('sg-one-north', 'us-ma-boston', 'us-nv-las-vegas-strip', 'us-pa-pittsburgh-hazelwood'):
        errors.append('unknown map city')
    elif not (maps/city).is_dir() or not any((maps/city).rglob('*.gpkg')):
        errors.append('missing map package')
    return errors, city


def main():
    parser = argparse.ArgumentParser()
    for name in ('inventory', 'logs', 'sensors', 'maps', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    if not (args.maps/'nuplan-maps-v1.0.json').is_file():
        raise FileNotFoundError('Map version metadata missing')
    passed, failed = [], []
    for entry in inventory['logs']:
        with (args.logs/(entry['log_name']+'.pkl')).open('rb') as stream:
            rows = pickle.load(stream)
        for anchor in entry['anchors']:
            errors, city = audit_window(anchor, rows, args.sensors, args.maps, inventory['official_history'])
            item = dict(anchor, map_location=city)
            if errors:
                failed.append(dict(item, errors=errors))
            else:
                passed.append(item)
        print('AUDITED_LOG', entry['log_name'], len(entry['anchors']), flush=True)
    result = dict(status='path_metadata_audit_not_training_split',
        source_inventory_sha=hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
        total=len(passed)+len(failed), passed=passed, failed=failed,
        passed_count=len(passed), failed_count=len(failed),
        limitations=['existence and nonempty files only; not every image/pointcloud decoded',
                     'map package availability only; no unpurchased map geometry read',
                     'only current-frame three cameras and lidar required by this TransFuser contract',
                     'coldstart/calibration/development/evaluation roles not assigned'],
        object_annotation_fields_accessed=False, optimizer_updates=0)
    if result['total'] != inventory['anchor_count']:
        raise ValueError('Silent sample loss')
    args.out.write_text(json.dumps(result, indent=2))
    print('WORKBOOK_SENSOR_AUDIT_DONE',result['passed_count'],result['failed_count'],flush=True)


if __name__ == '__main__':
    main()
