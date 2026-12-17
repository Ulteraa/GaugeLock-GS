"""Verify anchor identity and scene readiness before a costly GPU launch."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
from runtime_config import read_config

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def check(config):
    import numpy as np
    errors=[]
    for key in ['FOREGROUND_ANCHORS','BACKGROUND_SEEDS','ANCHOR_LOCK','ANCHOR_RESULT']:
        p=config[key]
        if not p.is_file():errors.append(f'Missing {key}: {p}')
    if errors:return errors
    lock=json.loads(config['ANCHOR_LOCK'].read_text())
    if lock.get('status')!='frozen':errors.append('Anchor lock status is not frozen')
    if lock.get('scene','').lower()!=config['SCENE'].lower():errors.append('Anchor lock scene mismatch')
    if lock.get('view_count')!=config['VIEW_COUNT']:errors.append('Anchor lock view count mismatch')
    if lock.get('fit_ids')!=config['FIT_IDS']:errors.append('Anchor lock fitting split mismatch')
    if 'HELDOUT_IDS' in config and lock.get('heldout_ids')!=config['HELDOUT_IDS']:
        errors.append('Anchor lock held-out split mismatch')
    for pathkey,hashkey,countkey in [('FOREGROUND_ANCHORS','foreground_anchor_sha256','foreground_count'),('BACKGROUND_SEEDS','background_seed_sha256','background_seed_count')]:
        path=config[pathkey]
        # Original records use foreground_sha256 in some preparation versions.
        expected=lock.get(hashkey,lock.get('foreground_sha256') if pathkey=='FOREGROUND_ANCHORS' else None)
        if expected!=sha(path):errors.append(f'Hash mismatch: {pathkey}')
        with np.load(path,allow_pickle=False) as z:
            for field in ['xyz','rgb','normal']:
                if field not in z:errors.append(f'{pathkey} lacks {field}')
                elif z[field].ndim!=2 or z[field].shape[1]!=3 or not np.isfinite(z[field]).all():
                    errors.append(f'{pathkey} has invalid {field}')
                elif 'xyz' in z and z[field].shape!=z['xyz'].shape:
                    errors.append(f'{pathkey} {field} shape differs from xyz')
            if 'xyz' in z and len(z['xyz'])!=lock.get(countkey):errors.append(f'{pathkey} count mismatch')
            if 'xyz' in z and not len(z['xyz']):errors.append(f'{pathkey} is empty')
            expected_frozen=pathkey=='FOREGROUND_ANCHORS'
            if 'frozen' not in z or z['frozen'].size!=1 or bool(z['frozen'].item())!=expected_frozen:
                errors.append(f'{pathkey} has wrong frozen flag')
    result=json.loads(config['ANCHOR_RESULT'].read_text())
    if result.get('status')!='pass' or result.get('scene','').lower()!=config['SCENE'].lower():
        errors.append('Anchor preparation result mismatch')
    if lock.get('foreground_centers_trainable') is not False:errors.append('Foreground centers are not explicitly locked')
    prepared=config['PREPARED_SCENE']
    if not (prepared/'PREPARATION.json').is_file():errors.append(f'Missing prepared-camera record: {prepared}')
    else:
        prep=json.loads((prepared/'PREPARATION.json').read_text())
        if prep.get('status')!='pass' or prep.get('view_count')!=config['VIEW_COUNT']:errors.append('Prepared scene record does not match protocol')
    return errors

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,choices=['tnt','mipnerf360'])
    p.add_argument('--scene',required=True);p.add_argument('--method',default='nobirth')
    p.add_argument('--workspace',default='/workspace');p.add_argument('--runs-root')
    a=p.parse_args();c=read_config(a.dataset,a.scene,a.method,a.workspace,a.runs_root)
    errors=check(c)
    print(json.dumps({'status':'fail' if errors else 'pass','scene':c['SCENE'],'errors':errors},indent=2))
    return bool(errors)
if __name__=='__main__':sys.exit(main())
