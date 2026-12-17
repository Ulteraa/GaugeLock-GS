#!/usr/bin/env python3
"""One command per dataset; scene changes are configuration changes."""
from pathlib import Path
import argparse
import json
import os
import shlex
import subprocess
import sys
from runtime_config import ROOT, read_config

STAGES=('config','prepare','anchors','train','mesh','status','doctor','script')

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=('dtu','tnt','mipnerf360'))
    p.add_argument('--scene',help='DTU scan number or scene name')
    p.add_argument('--list-scenes',action='store_true')
    p.add_argument('--stage',choices=STAGES,default='config')
    p.add_argument('--method',default='nobirth',choices=('nobirth','residualbirth'))
    p.add_argument('--workspace',type=Path,default=Path('/workspace'))
    p.add_argument('--runs-root',type=Path,help='Optional separate output root for fresh experiments')
    p.add_argument('--python',dest='python_path',type=Path,help='Training interpreter; defaults to WORKSPACE/venvs/gaugelock-gs/bin/python')
    p.add_argument('--colmap-python',type=Path,help='Dense COLMAP interpreter; separate CUDA12 environment')
    p.add_argument('--dry-run',action='store_true',help='Print exact commands without writing or launching anything')
    p.add_argument('--rho',choices=('0','0.10','0.25','inf'),default='0',help='DTU radius in millimetres')
    p.add_argument('--official-scan',type=Path,help='DTU official MVS input: images/, cams/, pair.txt')
    p.add_argument('--idr-scan',type=Path,help='DTU raw scene containing object masks')
    p.add_argument('--script',help='Module filename for the script stage; arguments follow --')
    return p

def command_plan(a):
    w=a.workspace.expanduser().resolve()
    cfg=read_config(a.dataset,a.scene,a.method,w,a.runs_root)
    py=str(a.python_path or w/'venvs/gaugelock-gs/bin/python')
    cp=str(a.colmap_python or w/'venvs/gaugelock-colmap-cuda12/bin/python')
    base=['--dataset',a.dataset,'--scene',a.scene,'--method',a.method,'--workspace',str(w)]
    if a.runs_root:base+=['--runs-root',str(a.runs_root.expanduser().resolve())]
    def module(name,*args,interpreter=py):
        return [interpreter,str(ROOT/'bootstrap.py'),*base,'--script',name,'--',*map(str,args)]
    check=[py,str(ROOT/'check_inputs.py'),*base]
    if a.stage=='script':
        if not a.script:raise ValueError('--stage script requires --script FILE.py')
        name=Path(a.script)
        if name.name!=str(name) or name.suffix!='.py' or not (ROOT/a.dataset/name).is_file():
            raise ValueError('Choose a Python filename from this dataset folder')
        return [module(a.script,*a.script_args)]
    if a.dataset=='dtu':
        if a.method!='nobirth':raise ValueError('DTU main radius sweep does not use the TnT residual-birth method')
        scan=cfg['SCAN'];tag={'0':'fixed_r0','0.10':'fixed_r0p10','0.25':'fixed_r0p25','inf':'fixed_rinf'}[a.rho]
        prep_root=w/'data/MonoMVSNet/dtu_test_train42';mvs=w/f'monomvsnet_scan{scan}_train42_n9'
        runroot=(a.runs_root.expanduser().resolve()/'dtu' if a.runs_root else w/'gaugelock_multiscan')/f'scan{scan}'
        if a.stage=='prepare':
            return [module('prepare_train42.py','--official-scan',a.official_scan or w/f'data/MonoMVSNet/dtu_test/scan{scan}',
                           '--idr-scan',a.idr_scan or w/f'data/DTU/dtu_scan{scan}','--output-root',prep_root)]
        if a.stage=='anchors':
            return [module('run_mvs.py','--repo',w/'external/MonoMVSNet','--data-root',prep_root,'--output',mvs,
                           '--checkpoint',w/'external/MonoMVSNet/checkpoints/dtu/dtu_best.ckpt')]
        if a.stage=='train':
            return [module('train_selected.py','--anchors',mvs/'anchors_frozen.npz','--prepared-scan',prep_root/f'scan{scan}',
                           '--output',runroot/tag,'--radius-mm',a.rho,'--cache-dir',w/f'gaugelock_cache_scan{scan}')]
        if a.stage=='mesh':
            if scan not in (24,37,40,55,63,65,69):
                raise ValueError('The common mesh protocol covers DTU scans 24, 37, 40, 55, 63, 65 and 69 only')
            return [module('common_mesh.py','--scan',scan,'--method',tag,'--output',runroot/'meshes'/tag,
                           '--project',ROOT/'common','--run',runroot/tag,'--anchors',mvs/'anchors_frozen.npz',
                           '--prepared-scan',prep_root/f'scan{scan}','--cache',w/f'gaugelock_common_mesh/cache/scan{scan}')]
    else:
        if a.stage=='prepare' and a.dataset=='mipnerf360':
            return [module('download_hf_assets.py'),module('prepare_mipnerf360_scene.py'),
                    module('prepare_dense_colmap.py',interpreter=cp),module('prepare_gaugelock_anchors.py'),check]
        if a.stage=='prepare' and a.dataset=='tnt':
            return [module('prepare_mvs.py'),module('derive_official_runner.py'),module('run_monomvs.py'),
                    module(f'prepare_anchors_{cfg["_anchor_policy"]}.py'),check]
        if a.stage=='anchors':
            name='prepare_gaugelock_anchors.py' if a.dataset=='mipnerf360' else f'prepare_anchors_{cfg["_anchor_policy"]}.py'
            return [module(name),check]
        if a.stage=='train':
            name='train_residualbirth.py' if a.method=='residualbirth' else 'train_reconstruction.py'
            return [check,module(name,'--resume','auto')]
        if a.stage=='mesh':
            raise ValueError('Tanks and Temples and Mip-NeRF 360 runs export the fixed anchors as a PLY file; only DTU has a mesh stage.')
    raise ValueError(f'Unsupported stage {a.stage}')

def status(a,cfg):
    if a.dataset=='dtu':
        w=a.workspace.resolve();scan=cfg['SCAN']
        root=(a.runs_root.resolve()/'dtu' if a.runs_root else w/'gaugelock_multiscan')/f'scan{scan}'
        paths=[root/tag/'RUN_RESULT.json' for tag in ('fixed_r0','fixed_r0p10','fixed_r0p25','fixed_rinf')]
    else:paths=[cfg['RUN_OUTPUT']/'RUN_RESULT.json']
    rows=[]
    for p in paths:
        row={'path':str(p),'status':'missing'}
        if p.is_file():
            data=json.loads(p.read_text());row.update(status=data.get('status','unknown'),steps=data.get('steps'))
        rows.append(row)
    print(json.dumps(rows,indent=2))

def main(argv=None):
    p=parser();a,extra=p.parse_known_args(argv)
    a.script_args=extra[1:] if extra and extra[0]=='--' else extra
    if extra and a.stage!='script':p.error(f'Unexpected arguments: {extra}')
    if a.list_scenes:
        if a.method=='residualbirth' and a.dataset!='tnt':p.error('ResidualBirth is available for TnT Ignatius only')
        data=json.loads((ROOT/a.dataset/('residualbirth.json' if a.method=='residualbirth' else 'scenes.json')).read_text())
        print(' '.join(map(str,data['available_scan_ids'] if a.dataset=='dtu' else data)))
        if a.dataset=='tnt':print('Note: the TnT Train warm-start study is not part of this release; this runner trains each scene from scratch.')
        return 0
    if not a.scene:p.error('--scene is required')
    try:
        cfg=read_config(a.dataset,a.scene,a.method,a.workspace,a.runs_root)
        if a.stage=='config':print(json.dumps(cfg,default=str,indent=2));return 0
        if a.stage=='status':status(a,cfg);return 0
        if a.stage=='doctor':
            py=str(a.python_path or a.workspace/'venvs/gaugelock-gs/bin/python')
            commands=[[py,str(ROOT/'doctor.py'),'--dataset',a.dataset]]
            if a.dataset=='mipnerf360':commands.append([str(a.colmap_python or a.workspace/'venvs/gaugelock-colmap-cuda12/bin/python'),str(ROOT/'doctor.py'),'--colmap'])
        else:commands=command_plan(a)
        for cmd in commands:print(shlex.join(cmd),flush=True)
        if a.dry_run:return 0
        needs_gpu = a.stage in ('train','mesh') or (a.stage=='prepare' and a.dataset!='dtu') or (a.stage=='anchors' and a.dataset=='dtu')
        if needs_gpu:
            gpu=os.environ.get('CUDA_VISIBLE_DEVICES','0')
            if os.environ.get('GAUGELOCK_ALLOW_SHARED_GPU','0')!='1':
                probe=subprocess.run(['nvidia-smi','-i',gpu,'--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True)
                if probe.returncode:raise RuntimeError('nvidia-smi could not verify the selected GPU')
                if any(line.strip().isdigit() for line in probe.stdout.splitlines()):raise RuntimeError('Selected GPU has an active process; choose an idle GPU')
        for cmd in commands:subprocess.run(cmd,check=True)
        return 0
    except (ValueError,RuntimeError,OSError,subprocess.CalledProcessError) as exc:
        print(f'ERROR: {exc}',file=sys.stderr);return 1

if __name__=='__main__':sys.exit(main())
