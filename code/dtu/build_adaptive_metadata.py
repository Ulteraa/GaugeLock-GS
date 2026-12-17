#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from harness_utils import *

PLY_TYPE={"char":"i1","int8":"i1","uchar":"u1","uint8":"u1","short":"<i2","int16":"<i2","ushort":"<u2","uint16":"<u2","int":"<i4","int32":"<i4","uint":"<u4","uint32":"<u4","float":"<f4","float32":"<f4","double":"<f8","float64":"<f8"}

def ply_vertex_memmap(path):
    props=[];fmt=None;n=None;inv=False
    with Path(path).open("rb") as f:
        if f.readline().strip()!=b"ply": raise RuntimeError("not PLY")
        while True:
            b=f.readline()
            if not b: raise RuntimeError("bad PLY header")
            s=b.decode("ascii").strip()
            if s.startswith("format "): fmt=s.split()[1]
            elif s.startswith("element "):
                q=s.split();inv=q[1]=="vertex"
                if inv:n=int(q[2])
            elif s.startswith("property ") and inv:
                q=s.split()
                if q[1]=="list": raise RuntimeError("vertex list unsupported")
                props.append((q[2],q[1]))
            elif s=="end_header": off=f.tell();break
    if fmt!="binary_little_endian": raise RuntimeError(f"expected binary little endian PLY, got {fmt}")
    dt=np.dtype([(name,PLY_TYPE[typ]) for name,typ in props])
    return np.memmap(path,mode="r",dtype=dt,offset=off,shape=(n,)),n,[x[0] for x in props]

def midcdf(x):
    x=np.asarray(x);_,inv,cnt=np.unique(x,return_inverse=True,return_counts=True)
    before=np.cumsum(np.r_[0,cnt[:-1]],dtype=np.int64); mid=(before+.5*cnt)/len(x)
    return mid[inv].astype(np.float32)

def solve_gamma(u,rmin,rmax,target):
    t=(target-rmin)/(rmax-rmin);u=np.clip(np.asarray(u,np.float64),1e-12,1);f=lambda g:float(np.mean(u**g));lo,hi=1e-6,128.
    if not(f(lo)>=t>=f(hi)):raise RuntimeError("gamma target not bracketed")
    for _ in range(90):
        m=(lo+hi)/2
        if f(m)>t:lo=m
        else:hi=m
    return (lo+hi)/2

def stats(x):
    x=np.asarray(x,np.float64);q=np.percentile(x,[1,5,10,25,50,75,90,95,99])
    return {"min":float(x.min()),"p01":float(q[0]),"p05":float(q[1]),"p10":float(q[2]),"p25":float(q[3]),"median":float(q[4]),"mean":float(x.mean()),"p75":float(q[5]),"p90":float(q[6]),"p95":float(q[7]),"p99":float(q[8]),"max":float(x.max())}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--scan",type=int,required=True);ap.add_argument("--mvs-dir",type=Path);ap.add_argument("--output",type=Path)
    ap.add_argument("--rho-min-mm",type=float,default=.02);ap.add_argument("--rho-max-mm",type=float,default=.25);ap.add_argument("--target-mean-rho-mm",type=float,default=.10);ap.add_argument("--shuffle-seed",type=int,default=2027)
    a=ap.parse_args();s=a.scan;mvs=(a.mvs_dir or Path(f"/workspace/monomvsnet_scan{s}_train42_n9")).resolve();out=(a.output or Path(f"/workspace/gaugelock_multiscan/scan{s}/adaptive_metadata")).resolve();out.mkdir(parents=True,exist_ok=True)
    rr=load_json(mvs/"RUN_RESULT.json")
    if rr.get("status")!="complete":raise SystemExit("STOP: MVS RUN_RESULT incomplete")
    if rr.get("heldout_used_for_geometry",[])!=[]:raise SystemExit("STOP: heldout geometry leakage")
    refs=[int(x) for x in rr["train_reference_views"]]
    if refs!=TRAIN: raise SystemExit(f"STOP: unexpected train split {refs}")
    anchors=mvs/"anchors_frozen.npz";raw=Path(rr["outputs"]["raw_ply"])
    if not raw.is_file(): raw=mvs/raw.name
    voxel=float(rr["voxel_mm"]);raw_expected=int(rr["raw_points"]);frozen_expected=int(rr["frozen_points"]);sha=sha256_file(anchors)
    z=np.load(anchors,allow_pickle=False);anchor=np.asarray(z["xyz"],np.float32);oldc=np.asarray(z["confidence"],np.float32);olds=np.asarray(z["support"],np.int32)
    if len(anchor)!=frozen_expected:raise RuntimeError("frozen count mismatch")
    pv=rr["per_view"]
    if [int(x["view_id"]) for x in pv]!=refs:raise RuntimeError("per_view/ref order mismatch")
    counts=np.asarray([int(x["points"]) for x in pv],np.int64)
    if int(counts.sum())!=raw_expected:raise RuntimeError("per-view count sum mismatch")
    mm,n,names=ply_vertex_memmap(raw)
    if n!=raw_expected:raise RuntimeError("raw PLY count mismatch")
    cf="confidence" if "confidence" in names else "conf"
    if cf not in names or "support" not in names:raise RuntimeError(f"raw PLY metadata fields absent: {names}")
    xyz=np.empty((n,3),np.float32);xyz[:,0]=mm["x"];xyz[:,1]=mm["y"];xyz[:,2]=mm["z"];conf=np.asarray(mm[cf],np.float32).copy();support=np.asarray(mm["support"],np.int32).copy();del mm
    refid=np.repeat(np.asarray(refs,np.int16),counts);keys=np.floor(xyz/np.float32(voxel)).astype(np.int64);order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]));ks=keys[order];xs=xyz[order];cs=conf[order];ss=support[order];rs=refid[order]
    start=np.r_[0,1+np.flatnonzero(np.any(ks[1:]!=ks[:-1],axis=1))].astype(np.int64);cnt=np.diff(np.r_[start,n]).astype(np.float32);groups=len(start)
    xo=(np.add.reduceat(xs,start,axis=0)/cnt[:,None]).astype(np.float32);co=np.maximum.reduceat(cs,start).astype(np.float32);so=np.maximum.reduceat(ss,start).astype(np.int32)
    exact_xyz=np.array_equal(xo,anchor);exact_c=np.array_equal(co,oldc);exact_s=np.array_equal(so,olds)
    if groups!=frozen_expected or not(exact_xyz and exact_c and exact_s):raise RuntimeError(f"exact reducer reproduction failed groups={groups}/{frozen_expected} xyz={exact_xyz} conf={exact_c} support={exact_s}")
    gstart=np.zeros(n,bool);gstart[start]=True;gid=np.cumsum(gstart,dtype=np.int32)-1;pair_start_b=gstart.copy();pair_start_b[1:]|=(rs[1:]!=rs[:-1]);ps=np.flatnonzero(pair_start_b).astype(np.int64);pcnt=np.diff(np.r_[ps,n]).astype(np.float64);pgid=gid[ps]
    pconf=np.add.reduceat(cs.astype(np.float64),ps)/pcnt;nv=np.bincount(pgid,minlength=groups).astype(np.int16);csum=np.bincount(pgid,weights=pconf,minlength=groups);c2=np.bincount(pgid,weights=pconf*pconf,minlength=groups);mc=csum/nv;vc=np.maximum(c2/nv-mc*mc,0);rawobs=np.bincount(gid,minlength=groups).astype(np.int32)
    Fc=midcdf(mc.astype(np.float32));Fv=midcdf(vc.astype(np.float32));Fn=midcdf(nv);u=np.clip(((1-Fc)+Fv+(1-Fn))/3,0,1).astype(np.float32);gamma=solve_gamma(u,a.rho_min_mm,a.rho_max_mm,a.target_mean_rho_mm);rho=(a.rho_min_mm+(a.rho_max_mm-a.rho_min_mm)*np.clip(u.astype(np.float64),1e-12,1)**gamma).astype(np.float32);rng=np.random.default_rng(a.shuffle_seed);perm=rng.permutation(groups);rhos=rho[perm].copy()
    if abs(float(rho.mean())-a.target_mean_rho_mm)>1e-6:raise RuntimeError("mean rho mismatch")
    if not np.array_equal(np.sort(rho),np.sort(rhos)):raise RuntimeError("shuffled multiset mismatch")
    npz=out/"adaptive_budgets_exact.npz";np.savez_compressed(npz,anchor_sha256=np.array(sha),anchor_count=np.array(groups,np.int64),voxel_mm=np.array(voxel,np.float32),mean_view_confidence=mc.astype(np.float32),variance_view_confidence=vc.astype(np.float32),distinct_reference_views=nv,raw_observation_count=rawobs,uncertainty=u,rho_adaptive_mm=rho,rho_shuffled_mm=rhos,shuffle_permutation=perm.astype(np.int32),gamma=np.array(gamma,np.float64),rho_min_mm=np.array(a.rho_min_mm,np.float32),rho_max_mm=np.array(a.rho_max_mm,np.float32),target_mean_rho_mm=np.array(a.target_mean_rho_mm,np.float32))
    rep={"schema":"gaugelock.adaptive_metadata.multiscan.exact.v1","status":"pass","scan":s,"checks":{"heldout_leakage_empty":True,"exact_xyz":exact_xyz,"exact_max_confidence":exact_c,"exact_max_support":exact_s,"group_count_matches":groups==frozen_expected,"adaptive_mean_matches_target":abs(float(rho.mean())-a.target_mean_rho_mm)<1e-6,"shuffle_multiset_exact":np.array_equal(np.sort(rho),np.sort(rhos)),"coordinates_modified":False},"provenance":{"mvs_run_result":str(mvs/"RUN_RESULT.json"),"anchors":str(anchors),"anchor_sha256":sha,"raw_ply":str(raw),"raw_points":n,"anchors_count":groups,"voxel_mm":voxel,"reference_views":refs},"method":{"rho_min_mm":a.rho_min_mm,"rho_max_mm":a.rho_max_mm,"target_mean_rho_mm":a.target_mean_rho_mm,"gamma":gamma,"shuffle_seed":a.shuffle_seed},"statistics":{"mean_view_confidence":stats(mc),"view_confidence_variance":stats(vc),"distinct_reference_views":stats(nv),"raw_observations":stats(rawobs),"uncertainty":stats(u),"adaptive_rho_mm":stats(rho)},"output_npz":str(npz),"output_npz_sha256":sha256_file(npz)}
    write_json(out/"ADAPTIVE_METADATA.json",rep);print(json.dumps(rep,indent=2));print("MULTISCAN ADAPTIVE METADATA: PASS")
if __name__=="__main__": main()
