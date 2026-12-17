# Consolidated from GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/download_hf_assets.py
from __future__ import annotations
from protocol import scene_text
import json
from huggingface_hub import HfApi, snapshot_download
from PIL import Image
from harness_utils import write_json
from protocol import GEOMETRY_ROOT, HF_DATASET_REPO, HF_DATASET_REVISION, SCENE, SOURCE_COLMAP, SOURCE_IMAGES, VIEW_COUNT
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
ASSET_RECORD = GEOMETRY_ROOT / 'HF_ASSETS.json'

def image_count(path) -> int:
    if not path.is_dir():
        return 0
    return sum((p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES for p in path.iterdir()))

def main() -> None:
    resolved = HfApi().repo_info(repo_id=HF_DATASET_REPO, repo_type='dataset', revision=HF_DATASET_REVISION).sha
    if resolved != HF_DATASET_REVISION:
        raise RuntimeError(f'dataset revision drift: requested {HF_DATASET_REVISION}, resolved {resolved}')
    snapshot_download(repo_id=HF_DATASET_REPO, repo_type='dataset', revision=resolved, allow_patterns=[f'{SCENE}/images/*', f'{SCENE}/sparse/0/*'], local_dir=SOURCE_IMAGES.parents[1])
    counts = {'training_and_dense_mvs_repository_images': image_count(SOURCE_IMAGES)}
    if any((value != VIEW_COUNT for value in counts.values())):
        raise RuntimeError(f"expected {VIEW_COUNT}{scene_text(' @SCENE_TITLE@ repository image files, found ')}{counts}")
    dimensions = []
    for path in sorted(SOURCE_IMAGES.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            with Image.open(path) as image:
                dimensions.append((int(image.width), int(image.height)))
    long_edges = [max(width, height) for width, height in dimensions]
    if not long_edges or min(long_edges) < 1000 or max(long_edges) > 1600:
        raise RuntimeError(f"{scene_text('@SCENE_TITLE@ repository images are not at the expected benchmark resolution: long-edge range=')}{min(long_edges, default=0)}..{max(long_edges, default=0)}")
    missing = [name for name in ('cameras.bin', 'images.bin', 'points3D.bin') if not (SOURCE_COLMAP / name).is_file()]
    if missing:
        raise RuntimeError(f'downloaded COLMAP sparse model is incomplete: {missing}')
    record = {'schema': 'gaugelock.mipnerf360.hf_assets.v4', 'status': 'pass', 'scene': SCENE, 'view_count': VIEW_COUNT, 'repository': HF_DATASET_REPO, 'revision_requested': HF_DATASET_REVISION, 'revision_resolved': resolved, 'counts': counts, 'repository_image_directory': f'{SCENE}/images', 'image_resolution_policy': 'use repository benchmark-resolution RGB directly; no second downsample', 'image_width_range': [min((width for width, _ in dimensions)), max((width for width, _ in dimensions))], 'image_height_range': [min((height for _, height in dimensions)), max((height for _, height in dimensions))], 'image_long_edge_range': [min(long_edges), max(long_edges)], 'geometry_policy': 'reconstruct transductive full-scene COLMAP dense fused point cloud', 'poisson_mesh_used': False, 'monomvsnet_used': False}
    GEOMETRY_ROOT.mkdir(parents=True, exist_ok=True)
    write_json(ASSET_RECORD, record)
    print(json.dumps(record, indent=2))
    print('GAUGELOCK MIPNERF360 HF ASSETS: PASS')
if __name__ == '__main__':
    main()
