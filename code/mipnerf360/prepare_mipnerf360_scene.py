# Consolidated from GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/prepare_mipnerf360_scene.py
from __future__ import annotations
from protocol import scene_text
import json
import os
import shutil
import struct
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image
from harness_utils import sha256, write_json
from protocol import FIT_IDS, HELDOUT_IDS, HF_DATASET_REPO, HF_DATASET_REVISION, PREPARED_SCENE, SCENE, SOURCE_COLMAP, SOURCE_IMAGES, SOURCE_SCENE, VIEW_COUNT
CAMERA_MODELS = {0: ('SIMPLE_PINHOLE', 3), 1: ('PINHOLE', 4), 2: ('SIMPLE_RADIAL', 4), 3: ('RADIAL', 5), 4: ('OPENCV', 8), 5: ('OPENCV_FISHEYE', 8), 6: ('FULL_OPENCV', 12), 7: ('FOV', 5), 8: ('SIMPLE_RADIAL_FISHEYE', 4), 9: ('RADIAL_FISHEYE', 5), 10: ('THIN_PRISM_FISHEYE', 12)}
SUPPORTED_IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}

def read_exact(handle, size: int) -> bytes:
    value = handle.read(size)
    if len(value) != size:
        raise RuntimeError('truncated COLMAP binary model')
    return value

def unpack(handle, fmt: str):
    size = struct.calcsize('<' + fmt)
    return struct.unpack('<' + fmt, read_exact(handle, size))

def read_cameras(path: Path) -> dict[int, dict]:
    cameras = {}
    with path.open('rb') as handle:
        count, = unpack(handle, 'Q')
        for _ in range(count):
            camera_id, model_id, width, height = unpack(handle, 'iiQQ')
            if model_id not in CAMERA_MODELS:
                raise RuntimeError(f'unsupported COLMAP camera model id: {model_id}')
            model, parameter_count = CAMERA_MODELS[model_id]
            params = np.asarray(unpack(handle, 'd' * parameter_count), dtype=np.float64)
            cameras[camera_id] = {'id': camera_id, 'model': model, 'width': int(width), 'height': int(height), 'params': params}
    return cameras

def read_c_string(handle) -> str:
    blocks = []
    while True:
        byte = read_exact(handle, 1)
        if byte == b'\x00':
            return b''.join(blocks).decode('utf8')
        blocks.append(byte)

def read_images(path: Path) -> dict[int, dict]:
    images = {}
    with path.open('rb') as handle:
        count, = unpack(handle, 'Q')
        for _ in range(count):
            values = unpack(handle, 'i' + 'd' * 7 + 'i')
            image_id = int(values[0])
            name = read_c_string(handle)
            point_count, = unpack(handle, 'Q')
            point_ids = np.empty(point_count, dtype=np.int64)
            for index in range(point_count):
                _, _, point_id = unpack(handle, 'ddq')
                point_ids[index] = point_id
            images[image_id] = {'id': image_id, 'qvec': np.asarray(values[1:5], dtype=np.float64), 'tvec': np.asarray(values[5:8], dtype=np.float64), 'camera_id': int(values[8]), 'name': name, 'point_ids': point_ids[point_ids >= 0]}
    return images

def read_points(path: Path) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    xyz = {}
    tracks = {}
    with path.open('rb') as handle:
        count, = unpack(handle, 'Q')
        for _ in range(count):
            point_id = int(unpack(handle, 'Q')[0])
            point_xyz = np.asarray(unpack(handle, 'ddd'), dtype=np.float64)
            read_exact(handle, 3)
            unpack(handle, 'd')
            track_count, = unpack(handle, 'Q')
            image_ids = np.empty(track_count, dtype=np.int32)
            for index in range(track_count):
                image_id, _ = unpack(handle, 'ii')
                image_ids[index] = image_id
            xyz[point_id] = point_xyz
            tracks[point_id] = image_ids
    return (xyz, tracks)

def qvec_to_rotation(qvec: np.ndarray) -> np.ndarray:
    qvec = qvec / np.linalg.norm(qvec)
    w, x, y, z = qvec
    return np.asarray([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y], [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x], [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]], dtype=np.float64)

def camera_intrinsic(camera: dict) -> np.ndarray:
    model = camera['model']
    params = camera['params']
    if model == 'SIMPLE_PINHOLE':
        focal, cx, cy = params
        fx = fy = focal
    elif model == 'PINHOLE':
        fx, fy, cx, cy = params
    else:
        raise RuntimeError(f'undistorted Mip-NeRF 360 model must be PINHOLE/SIMPLE_PINHOLE, found {model}')
    return np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

def camera_record(image: dict, camera: dict, points: dict[int, np.ndarray], image_size: tuple[int, int]) -> dict:
    rotation = qvec_to_rotation(image['qvec'])
    translation = image['tvec']
    extrinsic = np.eye(4, dtype=np.float64)
    extrinsic[:3, :3] = rotation
    extrinsic[:3, 3] = translation
    depths = []
    for point_id in image['point_ids']:
        point = points.get(int(point_id))
        if point is not None:
            depth = float((rotation @ point + translation)[2])
            if np.isfinite(depth) and depth > 0:
                depths.append(depth)
    intrinsic = camera_intrinsic(camera)
    width, height = image_size
    scale_x = width / camera['width']
    scale_y = height / camera['height']
    intrinsic[0, :] *= scale_x
    intrinsic[1, :] *= scale_y
    return {'K': intrinsic, 'E': extrinsic, 'depths': np.asarray(depths, dtype=np.float64), 'center': -(rotation.T @ translation), 'source_camera_size': [camera['width'], camera['height']], 'image_size': [width, height], 'intrinsic_scale': [scale_x, scale_y]}

def write_camera(path: Path, record: dict, global_range: tuple[float, float]) -> tuple[float, float]:
    depths = record['depths']
    if len(depths) >= 32:
        low, high = np.quantile(depths, [0.01, 0.99])
        depth_min = max(float(low) * 0.8, global_range[0])
        depth_max = min(float(high) * 1.2, global_range[1])
    else:
        depth_min, depth_max = global_range
    if not 0 < depth_min < depth_max:
        raise RuntimeError(f'invalid depth range for {path.name}: {depth_min}, {depth_max}')
    rows = ['extrinsic']
    rows.extend((' '.join((f'{value:.12g}' for value in row)) for row in record['E']))
    rows.extend(['', 'intrinsic'])
    rows.extend((' '.join((f'{value:.12g}' for value in row)) for row in record['K']))
    rows.extend(['', f'{depth_min:.12g} {depth_max:.12g}'])
    path.write_text('\n'.join(rows) + '\n')
    return (depth_min, depth_max)

def source_views(image: dict, tracks: dict[int, np.ndarray], original_to_view: dict[int, int], centers: np.ndarray, view_id: int, count: int=30) -> list[tuple[int, float]]:
    votes = Counter()
    for point_id in image['point_ids']:
        for original_id in tracks.get(int(point_id), ()):
            candidate = original_to_view.get(int(original_id))
            if candidate is not None and candidate != view_id:
                votes[candidate] += 1
    ranked = [(candidate, float(score)) for candidate, score in votes.most_common(count)]
    selected = {candidate for candidate, _ in ranked}
    if len(ranked) < count:
        distance = np.linalg.norm(centers - centers[view_id][None], axis=1)
        for candidate in np.argsort(distance):
            candidate = int(candidate)
            if candidate == view_id or candidate in selected:
                continue
            ranked.append((candidate, 1.0 / max(float(distance[candidate]), 1e-09)))
            selected.add(candidate)
            if len(ranked) == count:
                break
    return ranked

def main() -> None:
    required = [SOURCE_COLMAP / name for name in ('cameras.bin', 'images.bin', 'points3D.bin')]
    required.append(SOURCE_IMAGES)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f'STOP: missing Mip-NeRF 360 inputs: {missing}')
    if PREPARED_SCENE.exists():
        record_path = PREPARED_SCENE / 'PREPARATION.json'
        if record_path.is_file():
            record = json.loads(record_path.read_text())
            if record.get('status') == 'pass' and record.get('view_count') == VIEW_COUNT:
                print(json.dumps(record, indent=2))
                if record.get('fit_ids') == FIT_IDS and record.get('heldout_ids') == HELDOUT_IDS:
                    print(scene_text('GAUGELOCK MIPNERF360 @SCENE_UPPER@ PREPARATION: EXISTING PASS'))
                    return
                raise SystemExit('STOP: existing prepared split differs from protocol')
        raise SystemExit(f'STOP: refusing to overwrite incompatible prepared scene: {PREPARED_SCENE}')
    cameras = read_cameras(SOURCE_COLMAP / 'cameras.bin')
    images = read_images(SOURCE_COLMAP / 'images.bin')
    points, tracks = read_points(SOURCE_COLMAP / 'points3D.bin')
    ordered = sorted(images.values(), key=lambda row: Path(row['name']).name)
    if len(ordered) != VIEW_COUNT:
        raise RuntimeError(f'expected {VIEW_COUNT} registered images, found {len(ordered)}')
    source_names = {path.name for path in SOURCE_IMAGES.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES}
    model_names = {Path(row['name']).name for row in ordered}
    if source_names != model_names:
        raise RuntimeError('COLMAP registered-image names differ from Mip-NeRF 360 RGB files')
    records = []
    all_depths = []
    for image in ordered:
        camera = cameras[image['camera_id']]
        source_path = SOURCE_IMAGES / Path(image['name']).name
        with Image.open(source_path) as handle:
            image_size = handle.size
        if min(image_size) <= 0:
            raise RuntimeError(f'invalid image dimensions: {source_path.name}')
        record = camera_record(image, camera, points, image_size)
        records.append(record)
        if len(record['depths']):
            all_depths.append(record['depths'])
    global_depths = np.concatenate(all_depths)
    global_low, global_high = np.quantile(global_depths, [0.001, 0.999])
    global_range = (max(float(global_low) * 0.5, 1e-06), float(global_high) * 1.5)
    temporary = PREPARED_SCENE.with_name(PREPARED_SCENE.name + '.tmp')
    if temporary.exists():
        shutil.rmtree(temporary)
    for name in ('images', 'cams', 'cams_1'):
        (temporary / name).mkdir(parents=True, exist_ok=True)
    original_to_view = {int(row['id']): index for index, row in enumerate(ordered)}
    centers = np.stack([row['center'] for row in records])
    view_map = []
    depth_ranges = []
    pair_rows = [str(VIEW_COUNT)]
    for view_id, (image, record) in enumerate(zip(ordered, records)):
        original_name = Path(image['name']).name
        source_path = SOURCE_IMAGES / original_name
        image_link = temporary / 'images' / f'{view_id:08d}.jpg'
        os.symlink(source_path, image_link)
        camera_path = temporary / 'cams' / f'{view_id:08d}_cam.txt'
        depth_min, depth_max = write_camera(camera_path, record, global_range)
        os.symlink(Path('../cams') / camera_path.name, temporary / 'cams_1' / camera_path.name)
        ranked = source_views(image, tracks, original_to_view, centers, view_id)
        pair_rows.extend([str(view_id), str(len(ranked)) + ' ' + ' '.join((f'{candidate} {score:.8g}' for candidate, score in ranked))])
        view_map.append({'view_id': view_id, 'colmap_image_id': int(image['id']), 'source_name': original_name, 'camera_id': int(image['camera_id']), 'sparse_observations': int(len(image['point_ids']))})
        depth_ranges.append([depth_min, depth_max])
    (temporary / 'new_pair.txt').write_text('\n'.join(pair_rows) + '\n')
    write_json(temporary / 'VIEW_MAP.json', {'views': view_map})
    record = {'schema': scene_text('gaugelock.mipnerf360.@SCENE_LOWER@.preparation.v4'), 'status': 'pass', 'scene': SCENE, 'view_count': VIEW_COUNT, 'fit_view_count': len(FIT_IDS), 'heldout_view_count': len(HELDOUT_IDS), 'fit_ids': FIT_IDS, 'heldout_ids': HELDOUT_IDS, 'split': 'registered images sorted by filename; zero-based index modulo 8 is held out', 'scope': scene_text('@FIT_COUNT@ fit RGB views and @TEST_COUNT@ held-out RGB views; full-scene transductive dense COLMAP geometry'), 'source': str(SOURCE_SCENE), 'source_images': str(SOURCE_IMAGES), 'source_model': str(SOURCE_COLMAP), 'source_repository': HF_DATASET_REPO, 'source_revision_requested': HF_DATASET_REVISION, 'source_hashes': {name: sha256(SOURCE_COLMAP / name) for name in ('cameras.bin', 'images.bin', 'points3D.bin')}, 'camera_models': sorted({camera['model'] for camera in cameras.values()}), 'global_depth_range': list(global_range), 'per_view_depth_min': float(np.min(np.asarray(depth_ranges)[:, 0])), 'per_view_depth_max': float(np.max(np.asarray(depth_ranges)[:, 1])), 'pairing': 'top-30 sparse-COLMAP covisibility; camera-neighbor fallback', 'image_scale': 'repository benchmark-resolution inputs; no second downsample; intrinsics scaled independently by exact width/height ratios', 'heldout_rgb_excluded_from_fitting': True, 'heldout_nvs_claim': False, 'transductive_geometry': True}
    write_json(temporary / 'PREPARATION.json', record)
    PREPARED_SCENE.parent.mkdir(parents=True, exist_ok=True)
    temporary.replace(PREPARED_SCENE)
    print(json.dumps(record, indent=2))
    print(scene_text('GAUGELOCK MIPNERF360 @SCENE_UPPER@ PREPARATION: PASS'))
if __name__ == '__main__':
    main()
