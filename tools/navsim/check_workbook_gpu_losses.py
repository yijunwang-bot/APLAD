"""Real-input static TransFuser loss/gradient probe, no optimizer updates."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from unittest.mock import patch


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fixture', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu-uuid', required=True)
    args = p.parse_args()
    for _ in range(2):
        data = subprocess.check_output(['nvidia-smi', '-i', args.gpu_uuid,
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        memory, utilization = map(int, next(csv.reader(data.splitlines())))
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        if memory > 100 or utilization or any(row[0].strip() == args.gpu_uuid for row in csv.reader(processes.splitlines()) if row):
            raise RuntimeError('GPU occupied, refusing to start')
        time.sleep(3)
    import torch
    import torch.nn.functional as F
    import timm
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.agents.transfuser.transfuser_config import TransfuserConfig
    from navsim.agents.transfuser.transfuser_model import TransfuserModel
    from navsim.agents.transfuser.transfuser_loss import transfuser_loss, _agent_loss
    import navsim.agents.transfuser.transfuser_loss as native_module
    from workbook_targets import static_config
    from workbook_loss import losses
    torch.set_num_threads(4)
    torch.manual_seed(42)
    assert torch.cuda.device_count() == 1 and '2080 Ti' in torch.cuda.get_device_name(0)
    cfg = static_config(TransfuserConfig())
    factory = timm.create_model
    with patch.object(timm, 'create_model', side_effect=lambda *a, **kw: factory(*a, **dict(kw, pretrained=False))):
        model = TransfuserModel(TrajectorySampling(time_horizon=4., interval_length=.5), cfg).cuda().eval()
    data = torch.load(args.fixture, map_location='cpu', weights_only=True)
    x = {k: v[None].cuda() for k, v in data['features'].items()}
    truth = {k: v.cuda() for k, v in data['targets'].items()}
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    source = Path(native_module.__file__)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    pred = model(x)
    params = [p for p in model.parameters() if p.requires_grad]
    def gradients(value):
        grad = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        return [torch.zeros_like(p) if g is None else g for p, g in zip(params, grad)]
    native = transfuser_loss({k: v[None] for k, v in truth.items()}, pred, cfg)
    actual, audit = losses(pred, [truth], cfg)
    torch.testing.assert_close(sum(actual.values()), native, atol=1e-5, rtol=1e-5)
    a, b = gradients(sum(actual.values())), gradients(native)
    for ga, gb in zip(a, b):
        torch.testing.assert_close(ga, gb, atol=1e-5, rtol=1e-4)
    result = dict(cases={'DM': dict(loss=float(native), max_gradient_diff=max((ga-gb).abs().max().item() for ga, gb in zip(a,b)))},
        parameter_tensors=len(params), optimizer_updates=0, random_initialization=True,
        static_classes=4, source_sha=source_hash, gpu_uuid=args.gpu_uuid)
    del a, b
    for permission in ('P', 'D', 'M'):
        target = {'trajectory': truth['trajectory']}
        expected = cfg.trajectory_weight * F.l1_loss(pred['trajectory'], truth['trajectory'][None])
        if permission == 'D':
            target.update({k: truth[k] for k in ('agent_states', 'agent_labels')})
            cls, box = _agent_loss({k: truth[k][None] for k in ('agent_states','agent_labels')}, pred, cfg)
            expected = expected + cfg.agent_class_weight*cls + cfg.agent_box_weight*box
        if permission == 'M':
            target['bev_semantic_map'] = truth['bev_semantic_map']
            expected = expected + cfg.bev_semantic_weight*F.cross_entropy(pred['bev_semantic_map'], truth['bev_semantic_map'][None].long())
        terms, audit = losses(pred, [target], cfg)
        torch.testing.assert_close(sum(terms.values()), expected, atol=1e-5, rtol=1e-5)
        a, b = gradients(sum(terms.values())), gradients(expected)
        for ga, gb in zip(a,b):
            torch.testing.assert_close(ga, gb, atol=1e-5, rtol=1e-4)
        result['cases'][permission] = dict(audit=audit, max_gradient_diff=max((ga-gb).abs().max().item() for ga, gb in zip(a,b)))
        del a,b
    repeated = {k: torch.cat([v, v], dim=0) for k,v in pred.items()}
    empty = {k: v.clone() for k,v in truth.items()}
    empty['agent_states'].zero_()
    empty['agent_labels'].zero_()
    empty['bev_semantic_map'].zero_()
    for name, rows in (('batch2_DM_empty', [truth, empty]), ('batch2_mixed',
        [{k: truth[k] for k in ('trajectory','agent_states','agent_labels')},
         {k: empty[k] for k in ('trajectory','bev_semantic_map') }])):
        terms, audit = losses(repeated, rows, cfg)
        expected = cfg.trajectory_weight*F.l1_loss(repeated['trajectory'], torch.stack([r['trajectory'] for r in rows]))
        d = [i for i,r in enumerate(rows) if 'agent_labels' in r]
        m = [i for i,r in enumerate(rows) if 'bev_semantic_map' in r]
        cls, box = _agent_loss({k: torch.stack([rows[i][k] for i in d]) for k in ('agent_states','agent_labels')},
                             {k: repeated[k][d] for k in ('agent_states','agent_labels')}, cfg)
        expected = expected + cfg.agent_class_weight*cls + cfg.agent_box_weight*box
        expected = expected + cfg.bev_semantic_weight*F.cross_entropy(repeated['bev_semantic_map'][m],
            torch.stack([rows[i]['bev_semantic_map'] for i in m]).long())
        torch.testing.assert_close(sum(terms.values()), expected, atol=1e-5, rtol=1e-5)
        a,b = gradients(sum(terms.values())), gradients(expected)
        for ga,gb in zip(a,b):
            torch.testing.assert_close(ga,gb,atol=1e-5,rtol=1e-4)
        result['cases'][name] = dict(audit=audit, max_gradient_diff=max((ga-gb).abs().max().item() for ga,gb in zip(a,b)))
        del a,b
    for permission in ('D','M'):
        row = {k: empty[k] for k in (('trajectory','agent_states','agent_labels') if permission=='D' else ('trajectory','bev_semantic_map'))}
        terms,audit = losses(pred,[row],cfg)
        assert all(torch.isfinite(v) for v in terms.values())
        assert terms['loss_cls' if permission=='D' else 'loss_map'] > 0
        assert all(torch.isfinite(g).all() for g in gradients(sum(terms.values())))
        result['cases']['empty_'+permission] = dict(losses={k:float(v) for k,v in terms.items()}, finite_gradients=True)

    # Test common-parameter reachability using each direct task loss separately.
    classification, box = _agent_loss({k:truth[k][None] for k in ('agent_states','agent_labels')}, pred,cfg)
    gp = gradients(cfg.trajectory_weight*F.l1_loss(pred['trajectory'],truth['trajectory'][None]))
    gd = gradients(cfg.agent_class_weight*classification+cfg.agent_box_weight*box)
    gm = gradients(cfg.bev_semantic_weight*F.cross_entropy(pred['bev_semantic_map'],truth['bev_semantic_map'][None].long()))
    names = [n for n,p in model.named_parameters() if p.requires_grad]
    shared = [i for i,n in enumerate(names) if n.startswith('_backbone.') and
              all(g[i].norm().item()>1e-12 for g in (gp,gd,gm))]
    assert shared
    index = shared[0]
    value = params[index]
    delta = -1e-3*max(value.norm().item(),1.)*gp[index]/gp[index].norm()
    from torch.nn.utils.stateless import functional_call
    with torch.no_grad():
        virtual = functional_call(model,{names[index]:value+delta},(x,))['trajectory']
    change = (virtual-pred['trajectory']).abs().max().item()
    assert change>0 and torch.isfinite(virtual).all()
    result['parameter_path'] = dict(parameter=names[index], direct_gradient_norms=[g[index].norm().item() for g in (gp,gd,gm)],
        trajectory_max_change=change, functional_update_only=True)
    final_links = torch.autograd.grad(pred['trajectory'].sum(),
        [pred['agent_states'],pred['bev_semantic_map']],allow_unused=True,retain_graph=True)
    result['terminal_output_path'] = dict(agent_states_to_plan=final_links[0] is not None,
        semantic_logits_to_plan=final_links[1] is not None,
        warning='No path here does not rule out earlier task representations; do not claim full B acceptance')
    del gp,gd,gm
    assert all(torch.equal(original[k], v.detach().cpu()) for k,v in model.state_dict().items())
    assert source_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    result.update(state_unchanged=True, source_unchanged=True, peak_mib=torch.cuda.max_memory_allocated()/2**20)
    args.output.write_text(json.dumps(result, indent=2))
    print('WORKBOOK_GPU_LOSSES_DONE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
