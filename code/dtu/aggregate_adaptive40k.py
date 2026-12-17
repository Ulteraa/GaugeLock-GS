#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def load(p): return json.loads(Path(p).read_text())
def envfile(p):
    d={}
    for line in Path(p).read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1); d[k]=v.strip().strip('"').strip("'")
    return d

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--adaptive-env',type=Path,default=Path('/workspace/logs/gaugelock_adaptive40k_latest.env'))
    ap.add_argument('--alpha-env',type=Path,default=Path('/workspace/logs/gaugelock_alpha40k_latest.env'))
    ap.add_argument('--budget-npz',type=Path,default=Path('/workspace/gaugelock_adaptive_metadata_scan24_exact_v2/adaptive_budgets_exact_v2.npz'))
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    ae=envfile(a.adaptive_env); fe=envfile(a.alpha_env)
    rows=[]
    fixed=[
        ('fixed_r0','A0_R0','a0_r0',0.0),
        ('fixed_r0p10','A0_R0p10','a0_r0p10',.10),
        ('fixed_r0p25','A0_R0p25','a0_r0p25',.25),
        ('fixed_rinf','A0_Rinf','a0_rinf',math.inf),
    ]
    alpha_out=Path(fe['ALPHA_OUT'])
    for name,key,etag,rho in fixed:
        run=load(Path(fe[key])/'RUN_RESULT.json')
        geo=load(alpha_out/f'eval_{etag}_40000'/'results.json')
        d=run['center_displacement']['euclidean_mm']; f=run['final']
        rows.append({'method':name,'budget_type':'global','mean_nominal_budget_mm':rho,
            'psnr':f['psnr'],'foreground_psnr':f['foreground_psnr'],'ssim':f['ssim'],
            'alpha_iou':f['alpha_iou'],'dtu_accuracy_mm':geo['mean_d2s'],
            'dtu_completeness_mm':geo['mean_s2d'],'dtu_overall_mm':geo['overall'],
            'median_displacement_mm':d['median'],'p95_displacement_mm':d['p95'],
            'run':str(Path(fe[key]))})
    for name,key,etag in [('adaptive','ADAPTIVE_RUN','adaptive'),('shuffled','SHUFFLED_RUN','shuffled')]:
        run=load(Path(ae[key])/'RUN_RESULT.json')
        geo=load(a.output/f'eval_{etag}_40000'/'results.json')
        d=run['center_displacement']['euclidean_mm']; f=run['final']
        rows.append({'method':name,'budget_type':'per_anchor','mean_nominal_budget_mm':run['budget']['mean_nominal_budget_mm'],
            'psnr':f['psnr'],'foreground_psnr':f['foreground_psnr'],'ssim':f['ssim'],
            'alpha_iou':f['alpha_iou'],'dtu_accuracy_mm':geo['mean_d2s'],
            'dtu_completeness_mm':geo['mean_s2d'],'dtu_overall_mm':geo['overall'],
            'median_displacement_mm':d['median'],'p95_displacement_mm':d['p95'],
            'max_constraint_violation_mm':run['constraint']['max_violation_mm'],
            'saturation_fraction':run['constraint']['saturation_fraction'],
            'budget_utilization':run['constraint']['utilization'],
            'run':str(Path(ae[key]))})

    def row(name): return next(x for x in rows if x['method']==name)
    ad,sh,fx=row('adaptive'),row('shuffled'),row('fixed_r0p10')
    comparisons={
      'adaptive_minus_fixed_r0p10':{
        'delta_psnr_db':ad['psnr']-fx['psnr'],'delta_ssim':ad['ssim']-fx['ssim'],
        'delta_dtu_overall_mm':ad['dtu_overall_mm']-fx['dtu_overall_mm'],
        'delta_median_displacement_mm':ad['median_displacement_mm']-fx['median_displacement_mm'],
      },
      'adaptive_minus_shuffled':{
        'delta_psnr_db':ad['psnr']-sh['psnr'],'delta_ssim':ad['ssim']-sh['ssim'],
        'delta_dtu_overall_mm':ad['dtu_overall_mm']-sh['dtu_overall_mm'],
        'delta_median_displacement_mm':ad['median_displacement_mm']-sh['median_displacement_mm'],
      },
      'shuffled_minus_fixed_r0p10':{
        'delta_psnr_db':sh['psnr']-fx['psnr'],'delta_ssim':sh['ssim']-fx['ssim'],
        'delta_dtu_overall_mm':sh['dtu_overall_mm']-fx['dtu_overall_mm'],
      }
    }
    comparisons['adaptive_pareto_dominates_fixed_r0p10']=bool(
        ad['psnr']>=fx['psnr'] and ad['dtu_overall_mm']<=fx['dtu_overall_mm'] and
        (ad['psnr']>fx['psnr'] or ad['dtu_overall_mm']<fx['dtu_overall_mm'])
    )
    comparisons['adaptive_beats_shuffled_psnr']=bool(ad['psnr']>sh['psnr'])
    comparisons['adaptive_beats_shuffled_geometry']=bool(ad['dtu_overall_mm']<sh['dtu_overall_mm'])

    # Uncertainty-stratified realized displacement for the two per-anchor runs.
    bz=np.load(a.budget_npz,allow_pickle=False); u=np.asarray(bz['uncertainty'],np.float32)
    edges=np.quantile(u,[0,.2,.4,.6,.8,1.0])
    strata={}
    for name,key in [('adaptive','ADAPTIVE_RUN'),('shuffled','SHUFFLED_RUN')]:
        snap=np.load(Path(ae[key])/'geometry_snapshots'/'xyz_delta_040000.npz')
        mag=np.linalg.norm(np.asarray(snap['xyz_delta'],np.float32),axis=1)
        rec=[]
        for i in range(5):
            lo,hi=edges[i],edges[i+1]
            m=(u>=lo)&((u<=hi) if i==4 else (u<hi))
            rec.append({'quintile':i+1,'uncertainty_lo':float(lo),'uncertainty_hi':float(hi),
                        'anchors':int(m.sum()),'mean_displacement_mm':float(mag[m].mean()),
                        'median_displacement_mm':float(np.median(mag[m]))})
        strata[name]=rec

    result={'schema':'gaugelock.scan24.adaptive_budget40k.aggregate.v1','status':'complete',
            'rows':rows,'comparisons':comparisons,'uncertainty_quintiles':strata}
    (a.output/'ADAPTIVE40K_COMPARISON.json').write_text(json.dumps(result,indent=2)+'\n')

    md=['# GaugeLock uncertainty-adaptive hard budget, DTU scan24','',
        'All new branches use lambda_alpha=0, seed 1, SH1, identical scratch initialization, 40K steps, and no densification/pruning.',
        'Adaptive and shuffled use the exact same multiset of rho_i values with mean nominal budget 0.10 mm.','',
        '| method | mean nominal rho | PSNR ↑ | SSIM ↑ | alpha IoU ↑ | DTU overall ↓ | median move ↓ | p95 move ↓ |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        b='inf' if math.isinf(x['mean_nominal_budget_mm']) else f"{x['mean_nominal_budget_mm']:.4f}"
        md.append(f"| {x['method']} | {b} | {x['psnr']:.4f} | {x['ssim']:.5f} | {x['alpha_iou']:.5f} | {x['dtu_overall_mm']:.4f} | {x['median_displacement_mm']:.4f} | {x['p95_displacement_mm']:.4f} |")
    md += ['', '## Decisive comparisons','',
           f"- Adaptive − fixed rho=0.10: ΔPSNR {comparisons['adaptive_minus_fixed_r0p10']['delta_psnr_db']:+.4f} dB, ΔDTU {comparisons['adaptive_minus_fixed_r0p10']['delta_dtu_overall_mm']:+.4f} mm.",
           f"- Adaptive − shuffled: ΔPSNR {comparisons['adaptive_minus_shuffled']['delta_psnr_db']:+.4f} dB, ΔDTU {comparisons['adaptive_minus_shuffled']['delta_dtu_overall_mm']:+.4f} mm.",
           f"- Pareto-dominates fixed rho=0.10: {comparisons['adaptive_pareto_dominates_fixed_r0p10']}.",
           f"- Adaptive beats shuffled PSNR: {comparisons['adaptive_beats_shuffled_psnr']}; geometry: {comparisons['adaptive_beats_shuffled_geometry']}."]
    (a.output/'ADAPTIVE40K_COMPARISON.md').write_text('\n'.join(md)+'\n')

    fig=plt.figure(figsize=(7.2,4.8)); ax=fig.add_subplot(111)
    for x in rows:
        ax.scatter(x['dtu_overall_mm'],x['psnr'],s=70)
        ax.annotate(x['method'],(x['dtu_overall_mm'],x['psnr']),xytext=(5,4),textcoords='offset points',fontsize=8)
    ax.set_xlabel('DTU center-support error at 40K (mm) ↓');ax.set_ylabel('Held-out PSNR (dB) ↑')
    ax.grid(True,alpha=.25);fig.tight_layout();fig.savefig(a.output/'ADAPTIVE40K_PSNR_VS_GEOMETRY.png',dpi=180);plt.close(fig)

    fig=plt.figure(figsize=(7.2,4.8)); ax=fig.add_subplot(111)
    for name,key in [('adaptive','ADAPTIVE_RUN'),('shuffled','SHUFFLED_RUN')]:
        run=load(Path(ae[key])/'RUN_RESULT.json')
        pts=sorted((int(m['step']),float(m['metrics']['psnr'])) for m in run['milestones'])
        ax.plot([x[0] for x in pts],[x[1] for x in pts],marker='o',label=name)
    fixedrun=load(Path(fe['A0_R0p10'])/'RUN_RESULT.json')
    pts=sorted((int(m['step']),float(m['metrics']['psnr'])) for m in fixedrun['milestones'])
    ax.plot([x[0] for x in pts],[x[1] for x in pts],marker='o',label='fixed rho=0.10')
    ax.set_xlabel('Optimization steps');ax.set_ylabel('Held-out PSNR (dB) ↑');ax.grid(True,alpha=.25);ax.legend()
    fig.tight_layout();fig.savefig(a.output/'ADAPTIVE40K_CONVERGENCE.png',dpi=180);plt.close(fig)

    print('\n'.join(md));print('GAUGELOCK ADAPTIVE40K AGGREGATE: COMPLETE')

if __name__=='__main__': main()
