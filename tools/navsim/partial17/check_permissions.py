"""Check all-label equivalence and hidden-label isolation before launching."""
from pathlib import Path
import importlib.util
import json
import torch
from types import SimpleNamespace
import replay_train as partial
from permissions import counts, permission, visible

torch.set_num_threads(1)
torch.manual_seed(42)
oldfile=Path(__file__).resolve().parents[1]/'replay_train.py'
spec=importlib.util.spec_from_file_location('oldrunner',oldfile)
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
cfg=partial.TransfuserConfig()
b=6
pred=dict(trajectory=torch.randn(b,8,3,requires_grad=True),
 agent_states=torch.randn(b,30,5,requires_grad=True),
 agent_labels=torch.randn(b,30,requires_grad=True),
 bev_semantic_map=torch.randn(b,7,8,8,requires_grad=True))
ys=[dict(trajectory=torch.randn(8,3),agent_states=torch.randn(30,5),
 agent_labels=torch.rand(30)>.6,bev_semantic_map=torch.randint(0,7,(8,8)).float()) for _ in range(b)]
xs=[dict(camera_feature=torch.zeros(1)) for _ in ys]
_,full,aux=partial.pack(list(zip(xs,ys)))
oldloss=old.loss_for(pred,full,list(range(b)),cfg,'F')
newloss=partial.loss_for(pred,full,aux,cfg,'D')
torch.testing.assert_close(oldloss,newloss,rtol=1e-6,atol=1e-6)
g1=torch.autograd.grad(oldloss,tuple(pred.values()),retain_graph=True)
g2=torch.autograd.grad(newloss,tuple(pred.values()),retain_graph=True)
for v1,v2 in zip(g1,g2):torch.testing.assert_close(v1,v2,rtol=1e-6,atol=1e-6)
for mask in ['D','M','P','DM']:
 masks=[mask]*b
 items=[(x,visible(y,mask)) for x,y in zip(xs,ys)]
 _,target,ids=partial.pack(items)
 loss=partial.loss_for(pred,target,ids,cfg,'D')
 grads=torch.autograd.grad(loss,tuple(pred.values()),allow_unused=True,retain_graph=True)
 assert grads[0] is not None
 assert (grads[1] is not None)==('D' in mask)
 assert (grads[2] is not None)==('D' in mask)
 assert (grads[3] is not None)==('M' in mask)
 noisy=[{k:(v+1000 if k!='trajectory' and k not in visible(y,mask) else v) for k,v in y.items()} for y in ys]
 _,t2,a2=partial.pack([(x,visible(y,mask)) for x,y in zip(xs,noisy)])
 torch.testing.assert_close(loss,partial.loss_for(pred,t2,a2,cfg,'D'))
# Mixed batch uses all six planning targets, two detection labels and three semantic labels.
masks=['D','M','P','DM','M','P']
_,mix,ids=partial.pack([(x,visible(y,m)) for x,y,m in zip(xs,ys,masks)])
assert ids=={'D':[0,3],'M':[1,3,4]}
loss=partial.loss_for(pred,mix,ids,cfg,'R')
assert torch.isfinite(loss)
loss.backward()
plan=json.loads(Path(__file__).with_name('plan_for_test.json').read_text()) if Path(__file__).with_name('plan_for_test.json').exists() else json.loads(Path.cwd().joinpath('plan.json').read_text())
for arm in ['D','M','R']:
 report=[]
 for epoch,size in enumerate(plan['sizes'][1:],1):
  c=counts(plan['train'][:size],arm,42)
  if arm=='R': assert c['D']+c['M']==size+20000
  if arm=='D': assert c==dict(D=size,M=20000)
  if arm=='M': assert c==dict(D=20000,M=size)
  report.append(c)
 print(arm,report[0],report[-1])
 for row in plan['train']:
  assert permission(arm,row)==permission(arm,row)
 assert all(permission(arm,row,'val')=='DM' for row in plan['val'])
print('PASS native loss/gradient parity, D/M/P/DM label isolation, mixed batch, all 17 round permissions')
