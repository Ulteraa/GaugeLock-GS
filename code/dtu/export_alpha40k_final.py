#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement


def parse_env(path: Path) -> dict[str, str]:
    d={}
    for line in path.read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1); d[k]=v.strip().strip('"').strip("'")
    return d


def write_ply(path: Path, xyz: np.ndarray):
    arr=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4')])
    arr['x']=xyz[:,0];arr['y']=xyz[:,1];arr['z']=xyz[:,2]
    path.parent.mkdir(parents=True,exist_ok=True)
    PlyData([PlyElement.describe(arr,'vertex')],text=False).write(str(path))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--env',type=Path,default=Path('/workspace/logs/gaugelock_alpha40k_latest.env'))
    ap.add_argument('--anchors',type=Path,default=Path('/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz'))
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); env=parse_env(a.env)
    xyz=np.asarray(np.load(a.anchors)['xyz'],np.float32)
    specs=[
      ('a0_r0','A0_R0',0.0,0.0),('a0_r0p10','A0_R0p10',0.0,.10),('a0_r0p25','A0_R0p25',0.0,.25),('a0_rinf','A0_Rinf',0.0,math.inf),
      ('a005_r0','A005_R0',.05,0.0),('a005_r0p10','A005_R0p10',.05,.10),('a005_r0p25','A005_R0p25',.05,.25),('a005_rinf','A005_Rinf',.05,math.inf),
    ]
    rows=[]
    for tag,key,lam,rho in specs:
        run=Path(env[key]); snap=run/'geometry_snapshots'/'xyz_delta_040000.npz'
        if not snap.is_file(): raise SystemExit(f'STOP: missing {snap}')
        delta=np.asarray(np.load(snap)['xyz_delta'],np.float32)
        if delta.shape!=xyz.shape: raise SystemExit('STOP: delta shape mismatch')
        out=a.output/f'{tag}_040000.ply'; write_ply(out,xyz+delta)
        mag=np.linalg.norm(delta,axis=1)
        rows.append({'tag':tag,'lambda_alpha':lam,'radius_mm':rho,'ply':str(out),
                     'median_displacement_mm':float(np.median(mag)),'p95_displacement_mm':float(np.quantile(mag,.95))})
    (a.output/'ALPHA40K_CLOUD_MANIFEST.json').write_text(json.dumps({'count':len(xyz),'clouds':rows},indent=2)+'\n')
    print(json.dumps({'status':'pass','clouds':len(rows),'output':str(a.output)},indent=2))
if __name__=='__main__': main()
