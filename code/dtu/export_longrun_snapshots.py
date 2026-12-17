#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
from plyfile import PlyData, PlyElement


def parse_env(path: Path) -> dict[str,str]:
    out={}
    for line in path.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k,v=line.split('=',1); out[k]=v.strip().strip('"').strip("'")
    return out


def write_ply(path: Path, xyz: np.ndarray):
    xyz=np.asarray(xyz,np.float32)
    arr=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4')])
    arr['x']=xyz[:,0];arr['y']=xyz[:,1];arr['z']=xyz[:,2]
    path.parent.mkdir(parents=True,exist_ok=True)
    PlyData([PlyElement.describe(arr,'vertex')],text=False).write(str(path))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--env',type=Path,default=Path('/workspace/logs/gaugelock_longrun40k_latest.env'))
    ap.add_argument('--anchors',type=Path,default=Path('/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz'))
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--steps',default='30000,40000')
    a=ap.parse_args(); env=parse_env(a.env)
    xyz=np.asarray(np.load(a.anchors)['xyz'],np.float32)
    variants=[('r0','LONG_R0',0.0),('r0p10','LONG_R0p10',0.10),('r0p25','LONG_R0p25',0.25),('rinf','LONG_Rinf',math.inf)]
    rows=[]
    for tag,key,rho in variants:
        run=Path(env[key])
        for step in [int(x) for x in a.steps.split(',') if x.strip()]:
            snap=run/'geometry_snapshots'/f'xyz_delta_total_{step:06d}.npz'
            if not snap.is_file():
                raise SystemExit(f'STOP: missing geometry snapshot {snap}')
            delta=np.asarray(np.load(snap)['xyz_delta'],np.float32)
            if delta.shape!=xyz.shape: raise SystemExit(f'STOP: delta shape mismatch {delta.shape}')
            moved=xyz+delta
            out=a.output/f'{tag}_total_{step:06d}.ply'; write_ply(out,moved)
            mag=np.linalg.norm(delta,axis=1)
            rows.append({'tag':tag,'radius_mm':rho,'total_step':step,'ply':str(out),'median_displacement_mm':float(np.median(mag)),'p95_displacement_mm':float(np.quantile(mag,.95)),'max_displacement_mm':float(mag.max())})
    (a.output/'LONGRUN_CLOUD_MANIFEST.json').write_text(json.dumps({'count':len(xyz),'clouds':rows},indent=2)+'\n')
    print(json.dumps({'status':'pass','clouds':len(rows),'output':str(a.output)},indent=2))
if __name__=='__main__': main()
