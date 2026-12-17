#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from plyfile import PlyData, PlyElement


def parse_env(path: Path):
    vals = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        vals[k] = v.strip().strip('"').strip("'")
    return vals


def write_ply(path: Path, xyz: np.ndarray):
    xyz = np.asarray(xyz, dtype=np.float32)
    arr = np.empty(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4')])
    arr['x'] = xyz[:, 0]; arr['y'] = xyz[:, 1]; arr['z'] = xyz[:, 2]
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, 'vertex')], text=False).write(str(path))


def tag_for_radius(radius: float) -> str:
    return 'inf' if math.isinf(radius) else str(radius).replace('.', 'p')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--anchors', type=Path, default=Path('/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz'))
    ap.add_argument('--bounded-env', type=Path, default=Path('/workspace/logs/gaugelock_bounded_frontier_latest.env'))
    ap.add_argument('--output', type=Path, default=Path('/workspace/gaugelock_bounded_center_frontier'))
    args = ap.parse_args()
    env = parse_env(args.bounded_env)
    z = np.load(args.anchors)
    xyz = np.asarray(z['xyz'], dtype=np.float32)
    args.output.mkdir(parents=True, exist_ok=True)
    clouds = []
    frozen = args.output / 'frozen_monomvs.ply'
    write_ply(frozen, xyz)
    clouds.append({'name': 'frozen', 'ply': str(frozen), 'radius_mm': 0.0, 'checkpoint': None})
    for key in ['BOUND_RUN_0p05', 'BOUND_RUN_0p10', 'BOUND_RUN_0p25', 'BOUND_RUN_inf']:
        run = Path(env[key])
        ckpt = run / 'checkpoints' / 'bounded_center_k1_final.pt'
        state = torch.load(ckpt, map_location='cpu', weights_only=False)
        delta = state['model']['xyz_delta'].detach().cpu().numpy().astype(np.float32)
        meta = state.get('metadata', {})
        radius = float(meta.get('radius_mm', run.name.split('_')[-1].replace('p','.').replace('inf','inf')))
        moved = xyz + delta
        tag = tag_for_radius(radius)
        ply = args.output / f'bounded_radius_{tag}.ply'
        write_ply(ply, moved)
        clouds.append({
            'name': f'bounded_r_{tag}',
            'ply': str(ply),
            'checkpoint': str(ckpt),
            'radius_mm': radius,
            'median_displacement_mm': float(np.median(np.linalg.norm(delta, axis=1))),
            'p95_displacement_mm': float(np.quantile(np.linalg.norm(delta, axis=1), 0.95)),
        })
    (args.output / 'CLOUD_MANIFEST.json').write_text(json.dumps({'anchors': str(args.anchors), 'count': len(xyz), 'clouds': clouds}, indent=2))
    print(json.dumps({'status': 'pass', 'count': len(xyz), 'output': str(args.output), 'clouds': [c['name'] for c in clouds]}, indent=2))

if __name__ == '__main__':
    main()
