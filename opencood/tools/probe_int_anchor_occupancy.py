"""Compare consecutive occupied DAIR pillars on the same interior support."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.models.sub_modules.int_translation_anchor import TranslationAnchor
from opencood.tools.launch_int_memory import digest
from opencood.utils import pcd_utils


def occupancy(row, bounds, voxel, shape):
    cloud, _ = pcd_utils.read_pcd(row['pcd'])
    cloud = pcd_utils.mask_ego_points(pcd_utils.mask_points_by_range(cloud, bounds))
    cells = np.floor((cloud[:, :2] - bounds[:2]) / voxel).astype(int)
    grid = np.zeros(shape, dtype=bool)
    x, y = cells.T
    valid = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    grid[y[valid], x[valid]] = True
    return grid


def measure(rows, bounds, voxel, shape):
    counts = defaultdict(lambda: np.zeros((3, 2), dtype=np.int64))
    anchor = TranslationAnchor(voxel)
    last_segment = None
    shifted = pairs = 0
    for row in rows:
        reset, shift = anchor.locate(row['pose'], row['segment'] != last_segment or row.get('reset_before'))
        current = occupancy(row, bounds, voxel, shape)
        if not reset:
            dx, dy = (v - u for v, u in zip(shift, last_shift))
            h, w = shape
            y, x = abs(dy), abs(dx)
            view = current[y:h-y, x:w-x]
            for i, sign in enumerate((0, 1, -1)):
                old = previous[y+sign*dy:h-y+sign*dy, x+sign*dx:w-x+sign*dx]
                counts[row['scene']][i] += ((view & old).sum(), (view | old).sum())
            pairs += 1
            shifted += bool(dx or dy)
        previous, last_shift, last_segment = current, shift, row['segment']
    total = sum(counts.values())
    return dict(scans=len(rows), pairs=pairs, shifted_pairs=shifted, counts=total.tolist(),
                iou=(total[:, 0]/total[:, 1]).tolist(), scenes={k:v.tolist() for k,v in counts.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('plan', 'inputs', 'output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    cfg = load_yaml(str(a.inputs/'config.yaml'))['preprocess']
    bounds = np.array(cfg['cav_lidar_range'])
    voxel = np.array(cfg['args']['voxel_size'][:2])
    shape = tuple(np.rint((bounds[3:5]-bounds[:2])/voxel).astype(int)[::-1])
    plan = json.loads(a.plan.read_text())
    receipt = json.loads((a.plan.parent/'report.json').read_text())
    assert digest(a.plan) == receipt['plan']
    scenes = receipt['splits']['fit']['scenes']
    result = dict(columns=['fixed', 'translation', 'reverse'], counters=['intersection','union'],
                  plan=digest(a.plan), shape=list(map(int,shape)), code=digest(Path(__file__)))
    for key, ids in [('short_fit', scenes[:4]), ('monitor', scenes[-2:])]:
        rows = [r for r in plan['rows']['fit'] if r['scene'] in ids]
        assert all(r['split'] == 'train' and digest(Path(r['pcd'])) == plan['members'][r['pcd']] for r in rows)
        result[key] = measure(rows,bounds,voxel,shape)
    a.output.write_text(json.dumps(result,indent=2))
