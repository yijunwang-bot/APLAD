"""Validate and export six-arm cumulative NAVSIM round comparisons."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parent/'partial17'))
from permissions import counts
from replay_plan import digest


def read(path):
    return json.loads(path.read_text())


def summarize(old, new, plan_file, complete):
    plan=read(plan_file)
    baseline=read(old/'F/round_00.json')['val']
    rows=[]
    reference=read(old/'F/run.json')['signature']
    for arm,root in [(a,old) for a in ('P','F','F_box01')]+[(a,new) for a in ('R','D','M')]:
        sig=read(root/arm/'run.json')['signature']
        for key in ('plan','anchor','seed','lr','batch'):
            if sig[key]!=reference[key]: raise ValueError((arm,key))
        if sig['plan']!=digest(plan_file): raise ValueError('plan changed')
        for step in range(1,18):
            file=root/arm/f'round_{step:02}.json'
            if not file.exists() and not complete:continue
            row=read(file)
            val,t=row['val'],row['train']
            count=plan['sizes'][step]
            expected=counts(plan['train'][:count],arm,42) if arm in ('R','D','M') else None
            if t['samples']!=count or t['updates']!=math.ceil(count/96):raise ValueError(file)
            if expected:
                if t['aux']!=expected:raise ValueError((file,t['aux'],expected))
                nd,nm=expected['D'],expected['M']
            else:
                nd=nm=20000 if arm=='P' else count
                if t['aux']!=nd:raise ValueError(file)
            if val['n']!=baseline['n']:raise ValueError(file)
            for k in ('cv_ade','cv_fde','gt_dist'):
                if not math.isclose(val[k],baseline[k],abs_tol=1e-7):raise ValueError((file,k))
            if row['round']!=step:raise ValueError(file)
            rows.append(dict(arm=arm,round=step,samples=count,det_labels=nd,map_labels=nm,
                 updates=t['updates'],val=val['n'],ade=val['ade'],fde=val['fde'],
                 miou=val['miou'],recall=val['vehicles']['recall'],
                 precision=val['vehicles']['precision'],pred_dist=val['pred_dist'],
                 gt_dist=val['gt_dist'],cv_ade=val['cv_ade'],seconds=t['seconds']))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('old','new','plan','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--complete',action='store_true')
    a=p.parse_args()
    rows=summarize(a.old,a.new,a.plan,a.complete)
    with a.out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    print(json.dumps([r for r in rows if r['round']==17]))
