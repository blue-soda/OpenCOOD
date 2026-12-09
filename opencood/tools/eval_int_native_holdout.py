"""Locked evaluation of temporal and per-frame spiking backbones on internal DAIR scenes."""
import argparse
import hashlib
from pathlib import Path
import json

import torch
from opencood.tools import train_int_spike_pyramid as fit
from opencood.tools.audit_int_spike_pyramid_ops import ConvLedger


def continuous(core, spatial):
    branches = []
    for layer, up in zip((core.observation, core.coarse_encoder, core.deep_encoder), core.deblocks):
        spatial = layer(spatial)
        branches.append(up(spatial))
    x = core.readout(torch.cat(branches, dim=1))
    pred = dict(psm=core.cls_head(x), rm=core.reg_head(x))
    if core.dir_head is not None:
        pred['dm'] = core.dir_head(x)
    return pred


@torch.no_grad()
def run(a):
    torch.manual_seed(303)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.set_per_process_memory_fraction(.26)
    cfg = fit.load_yaml(str(a.inputs/'config.yaml'))
    cfg['data_augment'] = []
    plan = fit.read(a.plan)
    receipt = fit.read(a.plan.parent/'report.json')
    assert fit.digest(a.plan) == receipt['plan']
    rows = plan['rows']['internal']
    fingerprint = hashlib.sha256()
    for row in rows:
        assert row['split'] == 'train'
        fingerprint.update((str(row['scene'])+'/'+str(row['frame'])+'\n').encode())
        for key in ('pcd','label'):
            if row[key]:
                assert fit.digest(Path(row[key])) == plan['members'][row[key]]
    scenes = list(dict.fromkeys(r['scene'] for r in rows))
    assert len(rows)==636 and len(scenes)==12 and sum(r['supervised'] for r in rows)==457
    contract = fit.read(a.run/'contract.json')
    assert contract['plan']==receipt['plan'] and not set(scenes).intersection(contract['training']+contract['monitor'])
    assert contract['cap']==4 and contract['stage_caps']==[4,2,2]
    source = fit.build_source(a.inputs,cfg)
    ledger = None
    checkpoint = None
    if a.arm != 'continuous':
        assert bool(contract.get('memoryless')) == (a.arm == 'independent')
        checkpoint = fit.digest(a.run/'best.pt')
        weights = torch.load(a.run/'best.pt',map_location='cpu')
        assert weights['best']==fit.read(a.run/'report.json')['best_ap70']
        if a.arm != 'independent':
            assert checkpoint=='6a6c218358a24a2449b5419248768d4593cc71a99d7a2de1083d2bc66d05faab'
        net = fit.SpikePyramid(source.core,4,[4,2,2]).cuda()
        net.load_state_dict(weights['net'])
        ledger = ConvLedger(net)
        fit.delta_conv = ledger.count
    a.output.mkdir(exist_ok=False)
    fit.write_json(a.output/'contract.json',dict(arm=a.arm,plan=receipt['plan'],frames=fingerprint.hexdigest(),
                   checkpoint=checkpoint,scenes=scenes,code=fit.digest(Path(__file__))))
    ds,stream = fit.loader(rows,cfg,0,303)
    stats = {t:dict(tp=[],fp=[],gt=0,score=[]) for t in (.5,.7)}
    weak_hits = weak_total = 0
    state = None
    try:
        with (a.output/'frames.jsonl').open('x') as log:
            for i,sample in enumerate(stream):
                row = rows[i]
                assert sample['meta']['frame']==row['frame']
                ego = fit.to_device(sample['ego'],torch.device('cuda'))
                spatial = fit.spatial_input(source,ego)
                if ledger is None:
                    pred = continuous(source.core,spatial)
                else:
                    if a.arm!='carry' or i==0 or row.get('reset_before') or row['segment']!=rows[i-1]['segment']:
                        state = None
                    pred,state,_ = net(spatial,source.core,state)
                if not row['supervised']:
                    continue
                gt = ds.post.generate_gt_bbx(dict(ego=ego))
                result = fit.score(ds.post,ego,pred,gt,record_matches=True)
                cloud,_ = fit.pcd_utils.read_pcd(row['pcd'])
                cloud = fit.pcd_utils.mask_ego_points(fit.pcd_utils.mask_points_by_range(cloud,
                    cfg['preprocess']['cav_lidar_range']))[:,:3]
                weak = [6<=len(fit.box_utils.get_points_in_rotated_box_3d(cloud,b))<=20 for b in gt.cpu().numpy()]
                hit = sum(weak[k] for k in result['hit_ids'])
                weak_hits += hit
                weak_total += sum(weak)
                for t,counts in result['ap'].items():
                    for key in stats[t]:
                        stats[t][key] += counts[key]
                log.write(json.dumps(dict(scene=row['scene'],frame=row['frame'],weak=sum(weak),
                    hits=hit,ap70=result['ap'][.7]))+'\n')
    finally:
        if ledger is not None:
            fit.delta_conv = ledger.original
    assert weak_total==924
    out = dict(scans=len(rows),labelled=457,weak_hits=weak_hits,weak_total=weak_total,
               ap50=fit.calculate_ap(stats,.5)[0],ap70=fit.calculate_ap(stats,.7)[0])
    if ledger is not None:
        out['stage_per_scan'] = [(v/len(rows)).tolist() for v in ledger.totals.values()]
        out['columns'] = ['dense_valid_MAC','same_event_nonzero_MAC','repeat_unit_AC','unit_add_else_MAC_equal_cost_ops']
    fit.write_json(a.output/'report.json',out)
    print(json.dumps(out),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('inputs','plan','run','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--arm',choices=['carry','reset','independent','continuous'],required=True)
    run(p.parse_args())
