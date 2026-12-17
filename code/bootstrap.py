"""Execute one shared source module with an explicit, isolated scene config."""
from pathlib import Path
import argparse
import os
import runpy
import sys
from runtime_config import ROOT, read_config

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,choices=['dtu','tnt','mipnerf360'])
    p.add_argument('--scene',required=True)
    p.add_argument('--method',default='nobirth')
    p.add_argument('--workspace',default='/workspace')
    p.add_argument('--runs-root')
    p.add_argument('--script',required=True)
    a,rest=p.parse_known_args()
    if rest and rest[0]=='--':rest=rest[1:]
    os.environ.update(GL_SCENE=a.scene,GL_METHOD=a.method,GL_WORKSPACE=str(Path(a.workspace).resolve()),GL_PYTHON=sys.executable)
    if a.runs_root:os.environ['GL_RUNS_ROOT']=str(Path(a.runs_root).resolve())
    else:os.environ.pop('GL_RUNS_ROOT',None)
    source=ROOT/a.dataset
    read_config(a.dataset,a.scene,a.method,a.workspace,a.runs_root)
    script=(source/a.script).resolve()
    if not script.is_relative_to(source.resolve()) or not script.is_file():p.error(f'Unknown script {a.script}')
    sys.path[:0]=[str(source),str(ROOT/'common'),str(ROOT/'dtu'),str(ROOT)]
    # Put the chosen dataset ahead of dtu's modules with overlapping names.
    os.environ['PYTHONPATH']=os.pathsep.join(sys.path[:4])
    os.environ.setdefault('MPLBACKEND','Agg')
    os.environ.setdefault('OMP_NUM_THREADS','4')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
    sys.argv=[str(script),*rest]
    runpy.run_path(str(script),run_name='__main__')

if __name__=='__main__':main()
