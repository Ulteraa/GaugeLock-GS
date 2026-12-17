#!/usr/bin/env python3
import argparse
from pathlib import Path
import numpy as np
from plyfile import PlyData,PlyElement

def write_ply(path,xyz):
    xyz=np.asarray(xyz,np.float32);a=np.empty(len(xyz),dtype=[("x","<f4"),("y","<f4"),("z","<f4")]);a["x"]=xyz[:,0];a["y"]=xyz[:,1];a["z"]=xyz[:,2];Path(path).parent.mkdir(parents=True,exist_ok=True);PlyData([PlyElement.describe(a,"vertex")],text=False).write(str(path))

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--anchors",type=Path,required=True);ap.add_argument("--run",type=Path,required=True);ap.add_argument("--output",type=Path,required=True);a=ap.parse_args();xyz=np.asarray(np.load(a.anchors,allow_pickle=False)["xyz"],np.float32);snap=a.run/"geometry_snapshots"/"xyz_delta_040000.npz"
    if not snap.is_file():raise SystemExit(f"STOP: missing {snap}")
    d=np.asarray(np.load(snap,allow_pickle=False)["xyz_delta"],np.float32)
    if d.shape!=xyz.shape:raise SystemExit(f"STOP: delta shape {d.shape} != {xyz.shape}")
    write_ply(a.output,xyz+d);m=np.linalg.norm(d,axis=1);print({"points":len(xyz),"median_mm":float(np.median(m)),"p95_mm":float(np.percentile(m,95)),"output":str(a.output)})
if __name__=="__main__":main()
