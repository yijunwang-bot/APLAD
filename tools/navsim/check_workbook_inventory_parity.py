"""Compare frozen inventory with actual upstream SceneFilter/filter_scenes."""
import argparse
import hashlib
import json
from pathlib import Path
import yaml

from navsim.common.dataclasses import SceneFilter
from navsim.common.dataloader import filter_scenes


def main():
    parser=argparse.ArgumentParser()
    for name in ('inventory','logs','filter','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    document=json.loads(args.inventory.read_text())
    if document['non_overlap']:
        raise ValueError('Full upstream parity requires the official stride, not a thinned view')
    raw=yaml.safe_load(args.filter.read_text())
    config=SceneFilter(**{k:v for k,v in raw.items() if not k.startswith('_')})
    native,_=filter_scenes(args.logs,config)
    anchors=[a for log in document['logs'] for a in log['anchors']]
    actual={a['anchor_token'] for a in anchors}
    rejected={a['anchor_token'] for a in document['rejected_bad_timestamps']}
    assert len(actual)==len(anchors)
    assert actual==set(native)-rejected
    for anchor in anchors:
        assert anchor['window_tokens']==[r['token'] for r in native[anchor['anchor_token']]]
    result=dict(upstream_count=len(native),inventory_count=len(anchors),
        rejected_bad_time_count=len(rejected),token_sets_match=True,all_window_tokens_match=True,
        inventory_sha=hashlib.sha256(args.inventory.read_bytes()).hexdigest(),
        official_filter_sha=hashlib.sha256(args.filter.read_bytes()).hexdigest(),optimizer_updates=0)
    args.out.write_text(json.dumps(result,indent=2))
    print('WORKBOOK_INVENTORY_PARITY_DONE',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
