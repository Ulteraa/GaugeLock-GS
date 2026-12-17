#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import matplotlib.pyplot as plt


def load(p:Path): return json.loads(p.read_text())
def parse_env(p:Path):
    d={}
    for line in p.read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1); d[k]=v.strip().strip('"').strip("'")
    return d

def radius_label(r): return 'inf' if math.isinf(r) else f'{r:g}'

def metric_at(run,total):
    for m in run.get('milestones',[]):
        if int(m['total_step'])==int(total): return m
    if int(run['training_budget']['total_step'])==int(total):
        return {'total_step':total,'metrics':run['final'],'center_displacement':run['center_displacement']}
    raise KeyError(total)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--env',type=Path,default=Path('/workspace/logs/gaugelock_longrun40k_latest.env'));ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    env=parse_env(a.env)
    specs=[('rho=0','LONG_R0',0.0),('rho=0.10','LONG_R0p10',.10),('rho=0.25','LONG_R0p25',.25),('rho=inf','LONG_Rinf',math.inf)]
    runs=[]
    for name,key,rho in specs:
        p=Path(env[key]); r=load(p/'RUN_RESULT.json'); runs.append((name,p,rho,r))
    rows=[]
    for name,p,rho,r in runs:
        for step in (30000,40000):
            m=metric_at(r,step); g=load(a.output/f'eval_{key_for(rho)}_{step}'/'results.json')
            rows.append({'method':name,'radius_mm':rho,'total_step':step,'psnr':m['metrics']['psnr'],'foreground_psnr':m['metrics']['foreground_psnr'],'ssim':m['metrics']['ssim'],'alpha_iou':m['metrics']['alpha_iou'],'accuracy_mm':g['mean_d2s'],'completeness_mm':g['mean_s2d'],'overall_mm':g['overall'],'median_displacement_mm':m['center_displacement']['euclidean_mm']['median'],'p95_displacement_mm':m['center_displacement']['euclidean_mm']['p95']})
    out={'schema':'gaugelock.scan24.longrun40k.v1','status':'complete','rows':rows}
    (a.output/'LONGRUN_30K_40K.json').write_text(json.dumps(out,indent=2)+'\n')
    md=['# GaugeLock long-horizon convergence','', '| radius | total steps | PSNR ↑ | FG PSNR ↑ | SSIM ↑ | alpha IoU ↑ | DTU overall ↓ | median move | p95 move |','|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        md.append(f"| {radius_label(x['radius_mm'])} | {x['total_step']} | {x['psnr']:.4f} | {x['foreground_psnr']:.4f} | {x['ssim']:.5f} | {x['alpha_iou']:.5f} | {x['overall_mm']:.4f} | {x['median_displacement_mm']:.4f} | {x['p95_displacement_mm']:.4f} |")
    (a.output/'LONGRUN_30K_40K.md').write_text('\n'.join(md)+'\n')
    # convergence plot
    fig=plt.figure(figsize=(7.2,4.8));ax=fig.add_subplot(111)
    for name,p,rho,r in runs:
        pts=[]
        for m in r.get('milestones',[]): pts.append((int(m['total_step']),float(m['metrics']['psnr'])))
        pts=sorted(dict(pts).items())
        ax.plot([x for x,_ in pts],[y for _,y in pts],marker='o',label=name)
    ax.set_xlabel('Total optimization lineage steps');ax.set_ylabel('Held-out PSNR (dB) ↑');ax.grid(True,alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(a.output/'LONGRUN_PSNR_CONVERGENCE.png',dpi=180);plt.close(fig)
    # geometry appearance at 30k/40k
    fig=plt.figure(figsize=(7.2,4.8));ax=fig.add_subplot(111)
    for step,marker in [(30000,'o'),(40000,'s')]:
        sub=[x for x in rows if x['total_step']==step]
        ax.scatter([x['overall_mm'] for x in sub],[x['psnr'] for x in sub],marker=marker,s=60,label=f'{step//1000}k')
        for x in sub: ax.annotate(f"rho={radius_label(x['radius_mm'])}",(x['overall_mm'],x['psnr']),xytext=(5,5),textcoords='offset points',fontsize=8)
    ax.set_xlabel('DTU center-support error (mm) ↓');ax.set_ylabel('Held-out PSNR (dB) ↑');ax.grid(True,alpha=.25);ax.legend();fig.tight_layout();fig.savefig(a.output/'LONGRUN_PSNR_VS_GEOMETRY.png',dpi=180);plt.close(fig)
    print('\n'.join(md));print('GAUGELOCK LONGRUN AGGREGATE: COMPLETE')

def key_for(r):
    if math.isinf(r): return 'rinf'
    if r==0: return 'r0'
    if abs(r-.10)<1e-9: return 'r0p10'
    if abs(r-.25)<1e-9: return 'r0p25'
    raise ValueError(r)
if __name__=='__main__': main()
