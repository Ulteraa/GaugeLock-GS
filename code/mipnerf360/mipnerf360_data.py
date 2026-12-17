# Consolidated from GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/mipnerf360_data.py
from __future__ import annotations
from protocol import scene_text
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from gaugelock.data import Scene, View, read_cam_file
from image_utils import resize_rgb_and_intrinsics
from protocol import ALL_IDS, FIT_IDS, HELDOUT_IDS, MAX_RGB_LONG_EDGE, VIEW_COUNT

def load_mipnerf360_scene(prepared_scene: str | Path, *, max_long_edge: int=MAX_RGB_LONG_EDGE, view_ids: list[int] | None=None) -> Scene:
    prepared = Path(prepared_scene).resolve()
    record = json.loads((prepared / 'PREPARATION.json').read_text())
    if record.get('status') != 'pass' or record.get('view_count') != VIEW_COUNT or record.get('fit_ids') != FIT_IDS or (record.get('heldout_ids') != HELDOUT_IDS):
        raise RuntimeError(scene_text('Mip-NeRF 360 @SCENE_TITLE@ preparation record is incompatible'))
    requested = ALL_IDS.copy() if view_ids is None else list(view_ids)
    if len(requested) != len(set(requested)) or not set(requested) <= set(ALL_IDS):
        raise RuntimeError('invalid requested Mip-NeRF 360 view IDs')
    views: dict[int, View] = {}
    for view_id in requested:
        stem = f'{view_id:08d}'
        image_path = prepared / 'images' / f'{stem}.jpg'
        camera_path = prepared / 'cams' / f'{stem}_cam.txt'
        if not image_path.is_file() or not camera_path.is_file():
            raise FileNotFoundError(f"{scene_text('missing prepared @SCENE_TITLE@ view ')}{view_id}")
        with Image.open(image_path) as handle:
            image = np.asarray(handle.convert('RGB'), dtype=np.uint8)
        intrinsic, extrinsic = read_cam_file(camera_path)
        image, intrinsic = resize_rgb_and_intrinsics(image, intrinsic, max_long_edge)
        height, width = image.shape[:2]
        views[view_id] = View(view_id=view_id, name=stem, image=torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous(), mask=torch.ones((height, width), dtype=torch.float32), K=torch.from_numpy(intrinsic.astype(np.float32)), R=torch.from_numpy(extrinsic[:3, :3].astype(np.float32)), t=torch.from_numpy(extrinsic[:3, 3].astype(np.float32)), H=height, W=width)
    return Scene(views=views, train_ids=FIT_IDS.copy(), test_ids=HELDOUT_IDS.copy(), pair_path=prepared / 'new_pair.txt', prepared_scan=prepared, work_scale=1.0)
