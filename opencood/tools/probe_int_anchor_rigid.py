"""Compare ego-motion compensation before voxelization over shared observed ground."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from opencood.hypes_yaml.yaml_utils import load_yaml
from opencood.models.sub_modules.int_translation_anchor import TranslationAnchor
from opencood.tools.launch_int_memory import digest
from opencood.utils import pcd_utils


def grid(xy, bounds, voxel, shape):
    indices = np.floor((xy - bounds[:2]) / voxel).astype(int)
    x, y = indices.T
    h, w = shape
    valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    occupied = np.zeros(shape, dtype=bool)
    occupied[y[valid], x[valid]] = True
    return occupied


def planar(pose):
    pose = np.asarray(pose)
    yaw = math.atan2(pose[1, 0], pose[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]]), pose[:2, 3]


def measure(rows, bounds, voxel, shape):
    h, w = shape
    yy, xx = np.indices(shape)
    centers = (np.column_stack([xx.ravel(), yy.ravel()]) + .5) * voxel + bounds[:2]
    anchor = TranslationAnchor(voxel)
    counts = {}
    pairs = 0
    last_segment = None
    identity = np.eye(2)
    for row in rows:
        cloud, _ = pcd_utils.read_pcd(row['pcd'])
        xy = pcd_utils.mask_ego_points(pcd_utils.mask_points_by_range(cloud, bounds))[:, :2]
        rot, origin = planar(row['pose'])
        reset, shift = anchor.locate(row['pose'], row['segment'] != last_segment or row.get('reset_before'))
        if not reset:
            # Maps previous local points into the current frame (row-vector convention).
            turn = prev_rot.T @ rot
            translation = (prev_origin - origin) @ rot
            snapped = (np.array(prev_shift) - shift) * voxel
            transforms = [(identity, np.zeros(2)), (identity, snapped),
                          (identity, translation), (turn, translation)]
            support = np.ones(h*w, dtype=bool)
            grids = []
            for rotation, offset in transforms:
                previous_centers = (centers - offset) @ rotation.T
                support &= ((previous_centers >= bounds[:2]) & (previous_centers < bounds[3:5])).all(1)
                grids.append(grid(prev_xy @ rotation + offset, bounds, voxel, shape))
            support = support.reshape(shape)
            current = grid(xy, bounds, voxel, shape)
            scene = counts.setdefault(row['scene'], np.zeros((4, 2), dtype=np.int64))
            for i, old in enumerate(grids):
                scene[i] += ((old & current & support).sum(), ((old | current) & support).sum())
            pairs += 1
        prev_xy, prev_rot, prev_origin, prev_shift = xy, rot, origin, shift
        last_segment = row['segment']
    total = sum(counts.values())
    return dict(scans=len(rows), pairs=pairs, counts=total.tolist(), iou=(total[:,0]/total[:,1]).tolist(),
                scenes={k:v.tolist() for k,v in counts.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for key in ('plan','inputs','output'):
        p.add_argument('--'+key, type=Path, required=True)
    a = p.parse_args()
    cfg = load_yaml(str(a.inputs/'config.yaml'))['preprocess']
    bounds = np.array(cfg['cav_lidar_range'])
    voxel = np.array(cfg['args']['voxel_size'][:2])
    shape = tuple(np.rint((bounds[3:5]-bounds[:2])/voxel).astype(int)[::-1])
    receipt = json.loads((a.plan.parent/'report.json').read_text())
    assert digest(a.plan) == receipt['plan']
    plan = json.loads(a.plan.read_text())
    rows = plan['rows']['fit']
    scenes = receipt['splits']['fit']['scenes']
    result = dict(columns=['identity','snapped_anchor_translation','continuous_translation','rigid_SE2'],
                  counters=['intersection','union'], plan=digest(a.plan), code=digest(Path(__file__)))
    for key, ids in [('short_fit',scenes[:4]), ('monitor',scenes[-2:])]:
        selected = [r for r in rows if r['scene'] in ids]
        assert all(r['split']=='train' and digest(Path(r['pcd'])) == plan['members'][r['pcd']]
                   for r in selected)
        result[key] = measure(selected,bounds,voxel,shape)
    a.output.write_text(json.dumps(result,indent=2))
