#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from harness_utils import *
VARIANTS=["fixed_r0","fixed_r0p10","fixed_r0p25","fixed_rinf","adaptive","shuffled"]

def summarize(vals):
    x=np.asarray(vals,np.float64)
    if len(x)==0:return None
    sd=float(x.std(ddof=1)) if len(x)>1 else 0.;se=sd/(len(x)**.5) if len(x)>1 else 0.
    return {"n":len(x),"mean":float(x.mean()),"median":float(np.median(x)),"std":sd,"se":se,"ci95_normal":[float(x.mean()-1.96*se),float(x.mean()+1.96*se)],"min":float(x.min()),"max":float(x.max())}

def extract(run,geo,scan,variant):
    f=run["final"];d=run["center_displacement"]["euclidean_mm"]
    return {"scan":scan,"variant":variant,"psnr":float(f["psnr"]),"fg_psnr":float(f["foreground_psnr"]),"ssim":float(f["ssim"]),"alpha_iou":float(f["alpha_iou"]),"dtu_accuracy_mm":float(geo["mean_d2s"]),"dtu_completeness_mm":float(geo["mean_s2d"]),"dtu_overall_mm":float(geo["overall"]),"median_move_mm":float(d["median"]),"p95_move_mm":float(d["p95"])}

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,default=Path("/workspace/gaugelock_multiscan"));ap.add_argument("--scans",default="standard");ap.add_argument("--output",type=Path);a=ap.parse_args();scans=parse_scans(a.scans);out=(a.output or a.root/"aggregate");out.mkdir(parents=True,exist_ok=True);rows=[];missing=[]
    for s in scans:
        sr=a.root/f"scan{s}";imp=sr/"IMPORTED_EXISTING_SCAN24.json";imported=load_json(imp)["variants"] if imp.is_file() else None
        for v in VARIANTS:
            if imported and v in imported: rows.append(extract(imported[v]["run_result"],imported[v]["dtu"],s,v));continue
            run=sr/v/"RUN_RESULT.json";geo=sr/"eval"/v/"results.json"
            if run.is_file() and geo.is_file(): rows.append(extract(load_json(run),load_json(geo),s,v))
            else: missing.append({"scan":s,"variant":v,"run":run.is_file(),"eval":geo.is_file()})
    if rows:
        with (out/"MULTISCAN_ROWS.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
    by={(r["scan"],r["variant"]):r for r in rows};summaries={}
    for v in VARIANTS:
        vv=[r for r in rows if r["variant"]==v];summaries[v]={k:summarize([x[k] for x in vv]) for k in ["psnr","fg_psnr","ssim","alpha_iou","dtu_overall_mm","median_move_mm","p95_move_mm"]}
    paired={};pairs=[("fixed_r0p10","fixed_r0"),("fixed_r0p25","fixed_r0"),("fixed_rinf","fixed_r0"),("adaptive","shuffled"),("adaptive","fixed_r0p10")]
    for A,B in pairs:
        rec=[]
        for s in scans:
            if (s,A) in by and (s,B) in by:
                aa,bb=by[(s,A)],by[(s,B)];rec.append({"scan":s,"delta_psnr_db":aa["psnr"]-bb["psnr"],"delta_ssim":aa["ssim"]-bb["ssim"],"delta_dtu_overall_mm":aa["dtu_overall_mm"]-bb["dtu_overall_mm"],"delta_median_move_mm":aa["median_move_mm"]-bb["median_move_mm"]})
        paired[f"{A}_minus_{B}"]={"rows":rec,"delta_psnr_db":summarize([x["delta_psnr_db"] for x in rec]),"delta_ssim":summarize([x["delta_ssim"] for x in rec]),"delta_dtu_overall_mm":summarize([x["delta_dtu_overall_mm"] for x in rec]),"psnr_wins":sum(x["delta_psnr_db"]>0 for x in rec),"geometry_wins":sum(x["delta_dtu_overall_mm"]<0 for x in rec)}
    mono=[]
    for s in scans:
        vs=["fixed_r0","fixed_r0p10","fixed_r0p25","fixed_rinf"]
        if all((s,v) in by for v in vs):
            q=[by[(s,v)] for v in vs];mono.append({"scan":s,"psnr_monotone":all(q[i+1]["psnr"]>=q[i]["psnr"] for i in range(3)),"geometry_error_monotone":all(q[i+1]["dtu_overall_mm"]>=q[i]["dtu_overall_mm"] for i in range(3))})
    result={"schema":"gaugelock.multiscan.aggregate.v1","status":"complete","requested_scans":scans,"rows":rows,"summaries":summaries,"paired":paired,"global_frontier_monotonicity":mono,"missing":missing};write_json(out/"MULTISCAN_AGGREGATE.json",result)
    md=["# GaugeLock multi-scan DTU summary","",f"Requested scans: {', '.join(map(str,scans))}. Rows available: {len(rows)}.","","| scan | variant | PSNR ↑ | SSIM ↑ | DTU overall ↓ | median move ↓ | p95 move ↓ |","|---:|---|---:|---:|---:|---:|---:|"]
    for r in sorted(rows,key=lambda x:(x["scan"],VARIANTS.index(x["variant"]))): md.append(f"| {r['scan']} | {r['variant']} | {r['psnr']:.4f} | {r['ssim']:.5f} | {r['dtu_overall_mm']:.4f} | {r['median_move_mm']:.4f} | {r['p95_move_mm']:.4f} |")
    md += ["","## Paired effects",""]
    for k,v in paired.items():
        if not v["rows"]:continue
        dp=v["delta_psnr_db"];dg=v["delta_dtu_overall_mm"];md.append(f"- **{k}**: n={len(v['rows'])}, mean ΔPSNR={dp['mean']:+.4f} dB, mean ΔDTU={dg['mean']:+.4f} mm; PSNR wins={v['psnr_wins']}, geometry wins={v['geometry_wins']}.")
    md += ["","## Global-frontier monotonicity",""]
    if mono:
        md.append(f"- PSNR monotone on {sum(x['psnr_monotone'] for x in mono)}/{len(mono)} completed scans.");md.append(f"- DTU error monotone on {sum(x['geometry_error_monotone'] for x in mono)}/{len(mono)} completed scans.")
    (out/"MULTISCAN_SUMMARY.md").write_text("\n".join(md)+"\n")
    if rows:
        fig=plt.figure(figsize=(8,5.4));ax=fig.add_subplot(111)
        for v in VARIANTS:
            vv=[r for r in rows if r["variant"]==v]
            if vv:ax.scatter([r["dtu_overall_mm"] for r in vv],[r["psnr"] for r in vv],label=v,alpha=.75)
        ax.set_xlabel("DTU center-support error (mm) ↓");ax.set_ylabel("Held-out PSNR (dB) ↑");ax.grid(True,alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/"MULTISCAN_PSNR_VS_GEOMETRY.png",dpi=180);plt.close(fig)
    print("\n".join(md));print("MULTISCAN AGGREGATE: COMPLETE")
if __name__=="__main__":main()
