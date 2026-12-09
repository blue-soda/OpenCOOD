"""Calibrate signed counting steps on causal fit sequences and localize conversion loss."""
import argparse
import json
from pathlib import Path

import torch
from opencood.tools.train_int_spike_pyramid import (
    SpikePyramid, build_source, calculate_ap, digest, load_yaml, loader, read,
    score, spatial_input, to_device, write_json)


def stages(core):
    return (core.observation, core.coarse_encoder, core.deep_encoder)


def calibrate(source, rows, cfg, net):
    choices = torch.tensor([.03125,.0625,.09375,.125,.1875,.25,.375,.5,.75,1.,1.5,2.,3.,4.],
                           device='cuda')[:,None,None]
    errors, previous = {}, {}
    def observe(key, tensor):
        sampled = tensor.flatten(2)[0, :, ::43]
        old = previous.get(key, 0.)
        cap = net.input_sender.cap
        code = ((sampled - old)/choices).round().clamp(-cap, cap)
        sent = old + code*choices
        previous[key] = sent
        errors[key] = errors.get(key, 0.) + (sampled - sent).square().sum(-1)
    _, stream = loader(rows, cfg, 0, 303)
    for i, sample in enumerate(stream):
        assert sample['meta']['frame'] == rows[i]['frame']
        if i == 0 or rows[i]['segment'] != rows[i-1]['segment'] or rows[i].get('reset_before'):
            previous.clear()
        x = spatial_input(source, to_device(sample['ego'], torch.device('cuda')))
        observe('input_sender', x)
        for s, stage in enumerate(stages(source.core)):
            for b, block in enumerate(stage):
                y = block.bn1(block.conv1(x)).relu()
                observe('stages.%d.%d.sender1' % (s,b), y)
                skip = x if block.downsample is None else block.downsample(x)
                x = (block.bn2(block.conv2(y)) + skip).relu()
                observe('stages.%d.%d.sender2' % (s,b), x)
    table = {}
    for key, error in errors.items():
        selected = choices.flatten()[error.argmin(dim=0)]
        # Keep the reference step on channels unseen throughout calibration.
        selected = torch.where(error.amax(0) == 0, torch.full_like(selected,.25), selected)
        dict(net.named_modules())[key].log_step.copy_(selected.log().view(1,-1,1,1))
        table[key] = selected.tolist()
    return table


def detect(core, features):
    projected = [module(x) for module, x in zip(core.deblocks, features)]
    x = core.readout(torch.cat(projected, dim=1))
    pred = dict(psm=core.cls_head(x), rm=core.reg_head(x))
    if core.dir_head is not None:
        pred['dm'] = core.dir_head(x)
    return pred


@torch.no_grad()
def run(a):
    torch.manual_seed(303)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cfg = load_yaml(str(a.inputs/'config.yaml'))
    cfg['data_augment'] = []
    source = build_source(a.inputs, cfg)
    fixed = SpikePyramid(source.core,a.cap).cuda()
    calibrated = SpikePyramid(source.core,a.cap).cuda()
    plan = read(a.plan)
    receipt = read(a.plan.parent/'report.json')
    assert digest(a.plan) == receipt['plan']
    scenes = receipt['splits']['fit']['scenes']
    fit, monitor = ([r for r in plan['rows']['fit'] if r['scene'] in group]
                    for group in (scenes[:4],scenes[-2:]))
    assert not set(scenes[:4]).intersection(scenes[-2:])
    for r in fit + monitor:
        assert r['split'] == 'train'
        for key in ('pcd','label'):
            if r[key]:
                assert digest(Path(r[key])) == plan['members'][r[key]]
    a.output.mkdir(exist_ok=False)
    write_json(a.output/'contract.json', dict(plan=digest(a.plan), fit=scenes[:4], dev=scenes[-2:],
               fit_scans=len(fit), monitor_scans=len(monitor), code=digest(Path(__file__)),
               cap=a.cap, sampling='every 43rd spatial cell; per-channel accumulated reconstruction MSE',
               depth='0=input sender only, 1=+fine, 2=+middle, 3=+deep'))
    table = calibrate(source, fit, cfg, calibrated)
    write_json(a.output/'steps.json', table)
    torch.save(dict(net=calibrated.state_dict()), a.output/'initial.pt')
    print('calibrated', len(fit), flush=True)
    nets = {'fixed':fixed, 'calibrated':calibrated}
    stats = {}
    def measure(name, prediction):
        measured = score(ds.post,ego,prediction,gt)['ap']
        total = stats.setdefault(name, {t:dict(tp=[], fp=[], gt=0, score=[]) for t in (.5,.7)})
        for t, counts in measured.items():
            for key in total[t]:
                total[t][key] += counts[key]
    ds, stream = loader(monitor,cfg,0,303)
    previous = {}
    core = source.core
    for i,sample in enumerate(stream):
        row = monitor[i]
        assert row['frame'] == sample['meta']['frame']
        if i == 0 or row['segment'] != monitor[i-1]['segment'] or row.get('reset_before'):
            previous.clear()
        ego = to_device(sample['ego'],torch.device('cuda'))
        spatial = spatial_input(source,ego)
        labelled = row['supervised']
        if labelled:
            gt = ds.post.generate_gt_bbx(dict(ego=ego))
            def finish(prefix, x, features):
                values = list(features)
                for stage in stages(core)[len(values):]:
                    x = stage(x)
                    values.append(x)
                measure(prefix, detect(core, values))
            finish('continuous', spatial, [])
        for name, net in nets.items():
            delta, sent, _ = net.input_sender(spatial, previous.get(name,0.))
            previous[name] = sent
            values = []
            if labelled:
                finish(name+'_0', sent, values)
            for s, stage in enumerate(net.stages):
                for b, block in enumerate(stage):
                    key = (name,s,b)
                    delta, state, _ = block(delta,previous.get(key))
                    previous[key] = state
                values.append(state[3])
                if labelled:
                    finish(name+'_'+str(s+1),state[3],values)
    result = {key:{str(t):calculate_ap(total,t)[0] for t in total} for key,total in stats.items()}
    write_json(a.output/'report.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--cap', choices=(1,2,4), type=int, default=4)
    for name in ('inputs','plan','output'):
        p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())
