"""Inspect the supplied runtime; install nothing and start no training."""
import argparse
import importlib
import importlib.metadata
import json
import sys

def main():
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=('dtu','tnt','mipnerf360'));p.add_argument('--colmap',action='store_true');a=p.parse_args()
    rows={};errors=[]
    modules=['pycolmap','PIL','numpy'] if a.colmap else ['torch','numpy','scipy','PIL','plyfile','open3d','diff_surfel_rasterization','simple_knn._C']
    if a.dataset=='mipnerf360':modules.append('huggingface_hub')
    if a.dataset=='dtu':modules+=['cv2','matplotlib']
    for name in modules:
        try:
            m=importlib.import_module(name);rows[name]=getattr(m,'__version__','imported')
            if name=='torch' and not m.cuda.is_available():errors.append('torch CUDA unavailable')
            if name=='diff_surfel_rasterization' and hasattr(m,'ROOTSPLAT_MASS_MODE'):errors.append('Wrong mass-patched rasterizer')
            if name=='pycolmap':
                if m.__version__!='3.13.0' or importlib.metadata.version('pycolmap-cuda12')!='3.13.0':errors.append('Expected pycolmap-cuda12 3.13.0')
                if any(not hasattr(m,n) for n in ('undistort_images','patch_match_stereo','stereo_fusion')):errors.append('Missing dense COLMAP API')
        except Exception as exc:errors.append(f'{name}: {exc}')
    print(json.dumps({'python':sys.executable,'modules':rows,'errors':errors,'status':'fail' if errors else 'pass'},indent=2))
    return bool(errors)
if __name__=='__main__':sys.exit(main())
