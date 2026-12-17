# Consolidated from GaugeLock_TnT_Barn_NoBirth100K_v1/GaugeLock_TnT_Barn_NoBirth100K_v1/prepare_gaugelock_anchors.py
from __future__ import annotations
from protocol import scene_text
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from harness_utils import sha256, write_json
from image_utils import resize_rgb_and_intrinsics
from protocol import ANCHOR_LOCK, ANCHOR_RESULT, ANCHOR_ROOT, BACKGROUND_SEEDS, FIT_IDS, FOREGROUND_ANCHORS, FOREGROUND_TARGET_MAX, FOREGROUND_TARGET_MIN, MAX_RGB_LONG_EDGE, MONOMVS_PLY, PREPARED_SCENE, SEED, SHELL_LATITUDE_BINS, SHELL_LONGITUDE_BINS, SHELL_MIN_SUPPORT, SHELL_PIXEL_STRIDE, SHELL_RADIUS_MULTIPLIER, VIEW_COUNT

def read_camera(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [line.strip() for line in path.read_text().splitlines()]
    extrinsic = np.fromstring(' '.join(lines[1:5]), sep=' ').reshape(4, 4)
    intrinsic = np.fromstring(' '.join(lines[7:10]), sep=' ').reshape(3, 3)
    return (intrinsic, extrinsic)

def camera_center(extrinsic: np.ndarray) -> np.ndarray:
    return np.linalg.solve(extrinsic[:3, :3], -extrinsic[:3, 3])

def estimate_native_spacing(points: np.ndarray, seed: int) -> float:
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    sample_count = min(len(points), 200000)
    ids = rng.choice(len(points), size=sample_count, replace=False)
    sample = np.asarray(points[ids], dtype=np.float64)
    distances = cKDTree(sample).query(sample, k=2, workers=-1)[0][:, 1]
    sample_spacing = float(np.median(distances[distances > 0]))
    return sample_spacing * math.sqrt(sample_count / len(points))

def downsample_and_normalize(ply_path: Path):
    import open3d as o3d
    raw = o3d.io.read_point_cloud(str(ply_path))
    raw.remove_non_finite_points()
    raw_count = len(raw.points)
    if raw_count < 10000:
        raise RuntimeError(f"{scene_text('MonoMVS @SCENE_TITLE@ point cloud is too small: ')}{raw_count}")
    raw_points = np.asarray(raw.points)
    if not raw.has_colors():
        raise RuntimeError(scene_text('MonoMVS @SCENE_TITLE@ point cloud has no RGB colors'))
    native_spacing = estimate_native_spacing(raw_points, SEED)
    target = 0.5 * (FOREGROUND_TARGET_MIN + FOREGROUND_TARGET_MAX)
    voxel = max(native_spacing * math.sqrt(raw_count / target), native_spacing)
    selected = raw
    if raw_count > FOREGROUND_TARGET_MAX:
        for _ in range(8):
            candidate = raw.voxel_down_sample(voxel)
            count = len(candidate.points)
            selected = candidate
            if FOREGROUND_TARGET_MIN <= count <= FOREGROUND_TARGET_MAX:
                break
            if count <= 0:
                raise RuntimeError('voxel downsampling removed all MonoMVS points')
            voxel *= math.sqrt(count / target)
        if len(selected.points) > FOREGROUND_TARGET_MAX:
            voxel *= 1.05
            selected = raw.voxel_down_sample(voxel)
        if not FOREGROUND_TARGET_MIN <= len(selected.points) <= FOREGROUND_TARGET_MAX:
            raise RuntimeError(f"{scene_text('could not place @SCENE_TITLE@ trusted-anchor count inside the frozen capacity band: ')}{len(selected.points)}")
    points = np.asarray(selected.points, dtype=np.float32)
    colors = np.asarray(selected.colors, dtype=np.float64)
    rgb = np.clip(np.rint(255.0 * colors), 0, 255).astype(np.uint8)
    normal_radius = max(3.0 * voxel, 6.0 * native_spacing)
    selected.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=32))
    centers = []
    for view_id in FIT_IDS:
        _, extrinsic = read_camera(PREPARED_SCENE / 'cams' / f'{view_id:08d}_cam.txt')
        centers.append(camera_center(extrinsic))
    selected.orient_normals_towards_camera_location(np.median(np.stack(centers), axis=0))
    normals = np.asarray(selected.normals, dtype=np.float32)
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.clip(norm, 1e-12, None)
    if not np.isfinite(points).all() or not np.isfinite(normals).all():
        raise RuntimeError(scene_text('non-finite @SCENE_TITLE@ anchor geometry'))
    return (raw_count, points, rgb, normals, native_spacing, voxel, np.stack(centers))

def shell_samples(foreground_xyz: np.ndarray, camera_centers: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    center = np.median(foreground_xyz.astype(np.float64), axis=0)
    point_radius = float(np.linalg.norm(foreground_xyz.astype(np.float64) - center[None], axis=1).max())
    camera_radius = float(np.linalg.norm(camera_centers - center[None], axis=1).max())
    radius = SHELL_RADIUS_MULTIPLIER * max(point_radius, camera_radius)
    cells = SHELL_LONGITUDE_BINS * SHELL_LATITUDE_BINS
    count = np.zeros(cells, dtype=np.int64)
    rgb_sum = np.zeros((cells, 3), dtype=np.float64)
    direction_sum = np.zeros((cells, 3), dtype=np.float64)
    for ordinal, view_id in enumerate(FIT_IDS, start=1):
        image_path = PREPARED_SCENE / 'images' / f'{view_id:08d}.jpg'
        camera_path = PREPARED_SCENE / 'cams' / f'{view_id:08d}_cam.txt'
        with Image.open(image_path) as handle:
            image = np.asarray(handle.convert('RGB'), dtype=np.uint8)
        intrinsic, extrinsic = read_camera(camera_path)
        image, intrinsic = resize_rgb_and_intrinsics(image, intrinsic, MAX_RGB_LONG_EDGE)
        rotation = extrinsic[:3, :3]
        camera = camera_center(extrinsic)
        height, width = image.shape[:2]
        ys = np.arange(SHELL_PIXEL_STRIDE // 2, height, SHELL_PIXEL_STRIDE)
        xs = np.arange(SHELL_PIXEL_STRIDE // 2, width, SHELL_PIXEL_STRIDE)
        xx, yy = np.meshgrid(xs, ys, indexing='xy')
        x = xx.reshape(-1)
        y = yy.reshape(-1)
        camera_rays = np.column_stack(((x - intrinsic[0, 2]) / intrinsic[0, 0], (y - intrinsic[1, 2]) / intrinsic[1, 1], np.ones_like(x, dtype=np.float64)))
        world_rays = np.linalg.solve(rotation, camera_rays.T).T
        world_rays /= np.linalg.norm(world_rays, axis=1, keepdims=True).clip(1e-12)
        relative_camera = camera - center
        b = world_rays @ relative_camera
        c = float(relative_camera @ relative_camera - radius * radius)
        distance = -b + np.sqrt(np.maximum(b * b - c, 0.0))
        if np.any(distance <= 0):
            raise RuntimeError(f"camera {view_id}{scene_text(' is not inside the @SCENE_TITLE@ background sphere')}")
        point = camera[None] + distance[:, None] * world_rays
        direction = point - center[None]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-12)
        longitude = np.arctan2(direction[:, 0], direction[:, 2])
        latitude = np.arcsin(np.clip(direction[:, 1], -1.0, 1.0))
        bin_x = np.floor((longitude + math.pi) * (SHELL_LONGITUDE_BINS / (2.0 * math.pi))).astype(np.int64)
        bin_y = np.floor((latitude + 0.5 * math.pi) * (SHELL_LATITUDE_BINS / math.pi)).astype(np.int64)
        bin_x = np.clip(bin_x, 0, SHELL_LONGITUDE_BINS - 1)
        bin_y = np.clip(bin_y, 0, SHELL_LATITUDE_BINS - 1)
        ids = bin_y * SHELL_LONGITUDE_BINS + bin_x
        colors = image[y, x].astype(np.float64)
        count += np.bincount(ids, minlength=cells)
        for channel in range(3):
            rgb_sum[:, channel] += np.bincount(ids, weights=colors[:, channel], minlength=cells)
            direction_sum[:, channel] += np.bincount(ids, weights=direction[:, channel], minlength=cells)
        if ordinal == 1 or ordinal % 50 == 0 or ordinal == VIEW_COUNT:
            print(json.dumps({'stage': 'background_seed_accumulation', 'processed_views': ordinal, 'total_views': VIEW_COUNT}), flush=True)
    keep = count >= SHELL_MIN_SUPPORT
    support = count[keep]
    if len(support) < 10000:
        raise RuntimeError(f"{scene_text('@SCENE_TITLE@ background sphere has too few supported cells: ')}{len(support)}")
    direction = direction_sum[keep] / support[:, None]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-12)
    rgb = np.clip(np.rint(rgb_sum[keep] / support[:, None]), 0, 255).astype(np.uint8)
    arrays = {'xyz': (center[None] + radius * direction).astype(np.float32), 'rgb': rgb, 'normal': (-direction).astype(np.float32), 'confidence': np.minimum(1.0, support / 8.0).astype(np.float32), 'support': support.astype(np.int32), 'frozen': np.asarray(False), 'source_kind': np.full(len(support), 2, dtype=np.uint8)}
    metadata = {'kind': 'far-field spherical free/background initialization', 'count': int(len(support)), 'center_model_units': center.tolist(), 'radius_model_units': radius, 'longitude_bins': SHELL_LONGITUDE_BINS, 'latitude_bins': SHELL_LATITUDE_BINS, 'pixel_stride_at_rgb1600': SHELL_PIXEL_STRIDE, 'minimum_support': SHELL_MIN_SUPPORT, 'centers_trainable': True, 'topology_trainable': True, 'residual_derived': False}
    return (arrays, metadata)

def save_npz_atomic(path: Path, **arrays) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp.npz')
    np.savez(temporary, **arrays)
    temporary.replace(path)

def main() -> None:
    if ANCHOR_LOCK.is_file() and FOREGROUND_ANCHORS.is_file() and BACKGROUND_SEEDS.is_file():
        lock = json.loads(ANCHOR_LOCK.read_text())
        if lock.get('status') == 'frozen' and lock.get('foreground_sha256') == sha256(FOREGROUND_ANCHORS) and (lock.get('background_seed_sha256') == sha256(BACKGROUND_SEEDS)):
            print(json.dumps(lock, indent=2))
            print(scene_text('GAUGELOCK @SCENE_UPPER@ ANCHOR PREPARATION: EXISTING PASS'))
            return
    if ANCHOR_ROOT.exists() and any(ANCHOR_ROOT.iterdir()):
        raise SystemExit(f'STOP: refusing to overwrite nonempty anchor output: {ANCHOR_ROOT}')
    if not MONOMVS_PLY.is_file():
        raise SystemExit(f"{scene_text('STOP: missing MonoMVS @SCENE_TITLE@ point cloud: ')}{MONOMVS_PLY}")
    ANCHOR_ROOT.mkdir(parents=True, exist_ok=True)
    raw_count, xyz, rgb, normal, spacing, voxel, camera_centers = downsample_and_normalize(MONOMVS_PLY)
    foreground_arrays = {'xyz': xyz, 'rgb': rgb, 'normal': normal, 'confidence': np.ones(len(xyz), dtype=np.float32), 'support': np.ones(len(xyz), dtype=np.int32), 'frozen': np.asarray(True), 'source_index': np.arange(len(xyz), dtype=np.int64)}
    save_npz_atomic(FOREGROUND_ANCHORS, **foreground_arrays)
    background_arrays, background_metadata = shell_samples(xyz, camera_centers)
    save_npz_atomic(BACKGROUND_SEEDS, **background_arrays)
    center = np.median(xyz.astype(np.float64), axis=0)
    radius95 = np.quantile(np.linalg.norm(xyz.astype(np.float64) - center[None], axis=1), 0.95)
    scene_extent = float(max(radius95, np.linalg.norm(camera_centers - center[None], axis=1).max()))
    result = {'schema': scene_text('gaugelock.tnt_@SCENE_LOWER@.anchor_preparation.v1'), 'status': 'pass', 'scene': scene_text('@SCENE_TITLE@'), 'view_scope': scene_text('all @VIEW_COUNT@ views'), 'foreground': {'source': 'MonoMVSNet all-view fused point cloud', 'raw_ply': str(MONOMVS_PLY), 'raw_ply_sha256': sha256(MONOMVS_PLY), 'raw_count': int(raw_count), 'anchor_count': int(len(xyz)), 'voxel_size_model_units': float(voxel), 'estimated_native_spacing_model_units': float(spacing), 'centers_frozen': True}, 'background': background_metadata, 'scene_extent_model_units': scene_extent, 'initial_residual_seeding': False, 'online_residual_births': False}
    write_json(ANCHOR_RESULT, result)
    lock = {'schema': scene_text('gaugelock.tnt_@SCENE_LOWER@.anchor_lock.v1'), 'status': 'frozen', 'scene': scene_text('@SCENE_TITLE@'), 'view_count': VIEW_COUNT, 'fit_ids': FIT_IDS, 'heldout_nvs_claim': False, 'foreground_sha256': sha256(FOREGROUND_ANCHORS), 'background_seed_sha256': sha256(BACKGROUND_SEEDS), 'foreground_count': int(len(xyz)), 'background_seed_count': int(len(background_arrays['xyz'])), 'foreground_centers_trainable': False, 'foreground_trainable': ['appearance', 'opacity', 'scale', 'rotation'], 'background_trainable': ['center', 'appearance', 'opacity', 'scale', 'rotation'], 'background_topology': ['clone', 'split', 'prune'], 'background_residual_births': False, 'scene_extent_model_units': scene_extent, 'normal_estimation': {'method': 'Open3D hybrid-radius local PCA', 'radius_model_units': float(max(3.0 * voxel, 6.0 * spacing)), 'max_nn': 32}}
    write_json(ANCHOR_LOCK, lock)
    print(json.dumps(result, indent=2))
    print(json.dumps(lock, indent=2))
    print(scene_text('GAUGELOCK @SCENE_UPPER@ ANCHOR PREPARATION: PASS'))
if __name__ == '__main__':
    main()
