"""Select anchors explicitly before invoking the unchanged 40K trainer."""
from pathlib import Path
import argparse
import json
import runpy
import sys
import numpy as np
from check_inputs import sha

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--anchors',type=Path,required=True);p.add_argument('--prepared-scan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--radius-mm',required=True)
    p.add_argument('--cache-dir',type=Path,required=True)
    a=p.parse_args()
    if not a.anchors.is_file():raise FileNotFoundError(a.anchors)
    with np.load(a.anchors,allow_pickle=False) as z:
        if not bool(np.asarray(z['frozen']).item()):raise RuntimeError('DTU anchors must be frozen')
        count=len(z['xyz'])
        if count<=0 or not np.isfinite(z['xyz']).all():raise RuntimeError('Invalid anchors')
    result=a.output/'RUN_RESULT.json'
    if result.is_file():
        old=json.loads(result.read_text())
        opts=old.get('options',{})
        recorded=old.get('anchors',{}).get('sha256_before') or opts.get('expected_anchor_sha')
        if old.get('status')=='complete' and recorded==sha(a.anchors) and float(opts.get('radius_mm',-1))==float(a.radius_mm) and opts.get('steps')==40000 and opts.get('seed')==1 and opts.get('lambda_alpha')==0:
            print(f'Already complete: {result}');return
        raise RuntimeError(f'Existing result differs or is incomplete: {result}')
    sys.argv=['train_alpha_ablation40k.py','--anchors',str(a.anchors),'--prepared-scan',str(a.prepared_scan),
              '--output',str(a.output),'--steps','40000','--downscale','2','--seed','1','--sh-degree','1',
              '--expected-anchor-sha',sha(a.anchors),'--expected-anchor-count',str(count),
              '--radius-mm',a.radius_mm,'--lambda-alpha','0','--cache-dir',str(a.cache_dir)]
    runpy.run_path(str(Path(__file__).with_name('train_alpha_ablation40k.py')),run_name='__main__')
if __name__=='__main__':main()
