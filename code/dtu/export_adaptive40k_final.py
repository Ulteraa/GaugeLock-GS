#!/usr/bin/env python3
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from plyfile import PlyData,PlyElement

def parse_env(p):
    d={}
    for line in Path(p).read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1); d[k]=v.strip().strip('"').strip("'")
    return d

def write_ply(path,xyz):
    xyz=np.asarray(xyz,np.float32)
    a=np.empty(len(xyz),dtype=[('x','<f4'),('y','<f4'),('z','<f4')])
    a['x']=xyz[:,0];a['y']=xyz[:,1];a['z']=xyz[:,2]
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    PlyData([PlyElement.describe(a,'vertex')],text=False).write(str(path))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--env',type=Path,default=Path('/workspace/logs/gaugelock_adaptive40k_latest.env'))
    ap.add_argument('--anchors',type=Path,default=Path('/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz'))
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args(); env=parse_env(a.env)
    xyz=np.asarray(np.load(a.anchors)['xyz'],np.float32)
    rows=[]
    for tag,key in [('adaptive','ADAPTIVE_RUN'),('shuffled','SHUFFLED_RUN')]:
        run=Path(env[key]); snap=run/'geometry_snapshots'/'xyz_delta_040000.npz'
        if not snap.is_file(): raise SystemExit(f'STOP: missing {snap}')
        d=np.asarray(np.load(snap)['xyz_delta'],np.float32)
        if d.shape!=xyz.shape: raise SystemExit('STOP: delta shape mismatch')
        out=a.output/f'{tag}_040000.ply'; write_ply(out,xyz+d)
        m=np.linalg.norm(d,axis=1)
        rows.append({'tag':tag,'ply':str(out),'median_displacement_mm':float(np.median(m)),
                     'p95_displacement_mm':float(np.percentile(m,95))})
    (a.output/'ADAPTIVE40K_CLOUD_MANIFEST.json').write_text(json.dumps({'count':len(xyz),'clouds':rows},indent=2)+'\n')
    print(json.dumps({'status':'pass','clouds':2,'output':str(a.output)},indent=2))
if __name__=='__main__': main()
