#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import matplotlib.pyplot as plt


def load(p:Path): return json.loads(p.read_text())
def parse_env(p:Path):
    d={}
    for line in p.read_text().splitlines():
        if '=' in line:
            k,v=line.split('=',1); d[k]=v.strip().strip('"').strip("'")
    return d

def rho_label(r): return 'inf' if math.isinf(r) else f'{r:g}'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--env',type=Path,default=Path('/workspace/logs/gaugelock_alpha40k_latest.env')); ap.add_argument('--output',type=Path,required=True); a=ap.parse_args()
    env=parse_env(a.env)
    specs=[
      ('A0_R0',0.0,0.0,'a0_r0'),('A0_R0p10',0.0,.10,'a0_r0p10'),('A0_R0p25',0.0,.25,'a0_r0p25'),('A0_Rinf',0.0,math.inf,'a0_rinf'),
      ('A005_R0',.05,0.0,'a005_r0'),('A005_R0p10',.05,.10,'a005_r0p10'),('A005_R0p25',.05,.25,'a005_r0p25'),('A005_Rinf',.05,math.inf,'a005_rinf'),
    ]
    rows=[]; runs=[]
    for key,lam,rho,tag in specs:
        run_path=Path(env[key]); run=load(run_path/'RUN_RESULT.json'); g=load(a.output/f'eval_{tag}_40000'/'results.json')
        f=run['final']; d=run['center_displacement']['euclidean_mm']
        row={'lambda_alpha':lam,'radius_mm':rho,'steps':40000,'psnr':f['psnr'],'foreground_psnr':f['foreground_psnr'],
             'ssim':f['ssim'],'alpha_iou':f['alpha_iou'],'alpha_precision':f['alpha_precision'],'alpha_recall':f['alpha_recall'],
             'accuracy_mm':g['mean_d2s'],'completeness_mm':g['mean_s2d'],'overall_mm':g['overall'],
             'median_displacement_mm':d['median'],'p95_displacement_mm':d['p95'],'run':str(run_path)}
        rows.append(row); runs.append((lam,rho,run))
    # paired deltas: alpha=0 minus alpha=.05 at same rho
    pairs=[]
    for rho in [0.0,.10,.25,math.inf]:
        a0=next(x for x in rows if x['lambda_alpha']==0.0 and ((math.isinf(rho) and math.isinf(x['radius_mm'])) or x['radius_mm']==rho))
        a5=next(x for x in rows if x['lambda_alpha']==.05 and ((math.isinf(rho) and math.isinf(x['radius_mm'])) or x['radius_mm']==rho))
        pairs.append({'radius_mm':rho,'delta_psnr_a0_minus_a005':a0['psnr']-a5['psnr'],
                      'delta_ssim':a0['ssim']-a5['ssim'],'delta_alpha_iou':a0['alpha_iou']-a5['alpha_iou'],
                      'delta_dtu_overall_mm':a0['overall_mm']-a5['overall_mm']})
    out={'schema':'gaugelock.scan24.alpha_ablation40k.aggregate.v1','status':'complete','strict_from_scratch':True,'rows':rows,'paired_deltas':pairs}
    (a.output/'ALPHA40K_COMPARISON.json').write_text(json.dumps(out,indent=2)+'\n')
    md=['# GaugeLock 40K alpha-loss ablation','',
        'All eight branches start from identical deterministic scratch initialization; no 600-step warm start is used.', '',
        '| lambda_alpha | rho (mm) | PSNR ↑ | FG PSNR ↑ | SSIM ↑ | alpha IoU ↑ | DTU overall ↓ | median move | p95 move |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in rows:
        md.append(f"| {x['lambda_alpha']:.2f} | {rho_label(x['radius_mm'])} | {x['psnr']:.4f} | {x['foreground_psnr']:.4f} | {x['ssim']:.5f} | {x['alpha_iou']:.5f} | {x['overall_mm']:.4f} | {x['median_displacement_mm']:.4f} | {x['p95_displacement_mm']:.4f} |")
    md += ['', '## Paired effect of removing alpha loss (lambda=0 minus lambda=0.05)', '',
           '| rho (mm) | ΔPSNR | ΔSSIM | Δalpha IoU | ΔDTU overall (mm) |','|---:|---:|---:|---:|---:|']
    for x in pairs:
        md.append(f"| {rho_label(x['radius_mm'])} | {x['delta_psnr_a0_minus_a005']:+.4f} | {x['delta_ssim']:+.5f} | {x['delta_alpha_iou']:+.5f} | {x['delta_dtu_overall_mm']:+.4f} |")
    (a.output/'ALPHA40K_COMPARISON.md').write_text('\n'.join(md)+'\n')

    fig=plt.figure(figsize=(7.2,4.8)); ax=fig.add_subplot(111)
    for lam in [0.0,.05]:
        sub=[x for x in rows if x['lambda_alpha']==lam]
        xs=list(range(len(sub))); ys=[x['psnr'] for x in sub]
        ax.plot(xs,ys,marker='o',label=f'lambda_alpha={lam:g}')
    ax.set_xticks(range(4),['0','0.10','0.25','inf']); ax.set_xlabel('Center budget rho (mm)'); ax.set_ylabel('Held-out PSNR at 40K (dB) ↑'); ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(a.output/'ALPHA40K_PSNR_BY_RHO.png',dpi=180); plt.close(fig)

    fig=plt.figure(figsize=(7.2,4.8)); ax=fig.add_subplot(111)
    for lam in [0.0,.05]:
        sub=[x for x in rows if x['lambda_alpha']==lam]
        ax.scatter([x['overall_mm'] for x in sub],[x['psnr'] for x in sub],s=65,label=f'lambda_alpha={lam:g}')
        for x in sub: ax.annotate(f"rho={rho_label(x['radius_mm'])}",(x['overall_mm'],x['psnr']),xytext=(5,4),textcoords='offset points',fontsize=8)
    ax.set_xlabel('DTU center-support error at 40K (mm) ↓'); ax.set_ylabel('Held-out PSNR at 40K (dB) ↑'); ax.grid(True,alpha=.25); ax.legend(); fig.tight_layout(); fig.savefig(a.output/'ALPHA40K_GEOMETRY_VS_PSNR.png',dpi=180); plt.close(fig)

    fig=plt.figure(figsize=(7.2,4.8)); ax=fig.add_subplot(111)
    for lam,rho,run in runs:
        pts=sorted((int(m['step']),float(m['metrics']['psnr'])) for m in run.get('milestones',[]))
        ax.plot([p[0] for p in pts],[p[1] for p in pts],marker='o',label=f'a={lam:g},rho={rho_label(rho)}')
    ax.set_xlabel('Optimization steps'); ax.set_ylabel('Held-out PSNR (dB) ↑'); ax.grid(True,alpha=.25); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(a.output/'ALPHA40K_CONVERGENCE.png',dpi=180); plt.close(fig)
    print('\n'.join(md)); print('GAUGELOCK ALPHA40K AGGREGATE: COMPLETE')
if __name__=='__main__': main()
