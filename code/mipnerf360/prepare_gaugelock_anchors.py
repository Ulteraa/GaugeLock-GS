# Consolidated from GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/prepare_gaugelock_anchors.py
from __future__ import annotations
from protocol import scene_text
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
from harness_utils import sha256, write_json
from image_utils import resize_rgb_and_intrinsics
from protocol import ANCHOR_LOCK, ANCHOR_RESULT, ANCHOR_ROOT, BACKGROUND_SEEDS, FIT_IDS, FOREGROUND_ANCHORS, FOREGROUND_INLIER_QUANTILE, FOREGROUND_TARGET_MAX, FOREGROUND_TARGET_MIN, GEOMETRY_PROVENANCE, HELDOUT_NVS_CLAIM, HELDOUT_IDS, MAX_RGB_LONG_EDGE, PREPARED_SCENE, SCENE, SEED, SHELL_LATITUDE_BINS, SHELL_LONGITUDE_BINS, SHELL_MAX_RADIUS_TO_SCENE_EXTENT, SHELL_MIN_SUPPORT, SHELL_PIXEL_STRIDE, SHELL_POINT_RADIUS_QUANTILE, SHELL_RADIUS_MULTIPLIER, VIEW_COUNT, TRANSDUCTIVE_GEOMETRY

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
    positive = distances[np.isfinite(distances) & (distances > 0)]
    if len(positive) == 0:
        return 0.0
    sample_spacing = float(np.median(positive))
    return sample_spacing * math.sqrt(sample_count / len(points))

def read_dense_fused_cloud(ply_path: Path):
    """Read COLMAP stereo_fusion output as a colored point cloud."""
    import open3d as o3d
    cloud = o3d.io.read_point_cloud(str(ply_path), remove_nan_points=True, remove_infinite_points=True)
    if len(cloud.points) <= 0:
        raise RuntimeError('trusted dense fused PLY contains no finite points')
    if not cloud.has_colors():
        raise RuntimeError('trusted dense fused PLY has no RGB colors')
    return cloud

def int64_voxel_indices(points: np.ndarray, voxel: float) -> np.ndarray:
    """Return one deterministic source point per voxel using 64-bit indices."""
    if not np.isfinite(voxel) or voxel <= 0:
        raise RuntimeError(f'invalid {SCENE} voxel size: {voxel}')
    points64 = np.asarray(points, dtype=np.float64)
    origin = points64.min(axis=0) - 0.5 * voxel
    coordinates = (points64 - origin[None]) / voxel
    maximum_coordinate = float(coordinates.max())
    if not np.isfinite(maximum_coordinate) or maximum_coordinate >= 2.0 ** 52:
        raise RuntimeError(f'{SCENE} voxel coordinates exceed exact float64 integer resolution: {maximum_coordinate}')
    keys = np.floor(coordinates).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first.astype(np.int64, copy=False))

def source_subset(raw, indices: np.ndarray):
    import open3d as o3d
    selected = o3d.geometry.PointCloud()
    selected.points = o3d.utility.Vector3dVector(np.asarray(raw.points)[indices])
    if raw.has_colors():
        selected.colors = o3d.utility.Vector3dVector(np.asarray(raw.colors)[indices])
    return selected

def adaptive_voxel_down_sample(raw, voxel: float, open3d_minimum: float):
    """Use Open3D when possible and an int64 voxel grid below its int32 limit."""
    if voxel >= open3d_minimum:
        try:
            return (raw.voxel_down_sample(voxel), 'open3d_voxel_average')
        except RuntimeError as error:
            if 'voxel_size is too small' not in str(error):
                raise
    indices = int64_voxel_indices(np.asarray(raw.points), voxel)
    return (source_subset(raw, indices), 'int64_voxel_representative')

def deterministic_capacity_subset(raw, count: int):
    indices = np.linspace(0, len(raw.points) - 1, count, dtype=np.int64)
    return source_subset(raw, indices)

def downsample_and_normalize(ply_path: Path):
    import open3d as o3d
    raw = read_dense_fused_cloud(ply_path)
    raw.remove_non_finite_points()
    raw_count = len(raw.points)
    if raw_count < 10000:
        raise RuntimeError(f'{SCENE} geometry point cloud is too small: {raw_count}')
    raw_points = np.asarray(raw.points)
    if not raw.has_colors():
        raise RuntimeError(f'{SCENE} geometry point cloud has no RGB colors')
    native_spacing = estimate_native_spacing(raw_points, SEED)
    span = float(np.ptp(raw_points.astype(np.float64), axis=0).max())
    if not np.isfinite(span) or span <= 0:
        raise RuntimeError(f'invalid {SCENE} point-cloud span: {span}')
    minimum_open3d_voxel = 4.0 * span / float(np.iinfo(np.int32).max)
    target = 0.5 * (FOREGROUND_TARGET_MIN + FOREGROUND_TARGET_MAX)
    voxel = max(native_spacing * math.sqrt(raw_count / target), native_spacing)
    if not np.isfinite(voxel) or voxel <= 0:
        voxel = minimum_open3d_voxel
    selected = raw
    downsampling_method = 'none_raw_within_capacity'
    if raw_count > FOREGROUND_TARGET_MAX:
        too_many_voxel = None
        too_few_voxel = None
        best = None
        best_error = float('inf')
        best_voxel = voxel
        best_method = ''
        for _ in range(16):
            candidate, method = adaptive_voxel_down_sample(raw, voxel, minimum_open3d_voxel)
            count = len(candidate.points)
            error = abs(count - target)
            if error < best_error:
                best = candidate
                best_error = error
                best_voxel = voxel
                best_method = method
            if FOREGROUND_TARGET_MIN <= count <= FOREGROUND_TARGET_MAX:
                selected = candidate
                downsampling_method = method
                break
            if count <= 0:
                raise RuntimeError('voxel downsampling removed all geometry points')
            if count > FOREGROUND_TARGET_MAX:
                too_many_voxel = voxel
            else:
                too_few_voxel = voxel
            if too_many_voxel is not None and too_few_voxel is not None:
                voxel = math.sqrt(too_many_voxel * too_few_voxel)
            else:
                voxel *= math.sqrt(count / target)
        else:
            selected = best
            voxel = best_voxel
            downsampling_method = best_method
        if not FOREGROUND_TARGET_MIN <= len(selected.points) <= FOREGROUND_TARGET_MAX:
            selected = deterministic_capacity_subset(raw, int(target))
            downsampling_method = 'deterministic_raw_capacity_fallback'
    selected_points = np.asarray(selected.points, dtype=np.float64)
    robust_center = np.median(selected_points, axis=0)
    selected_radius = np.linalg.norm(selected_points - robust_center[None], axis=1)
    keep_count = max(min(len(selected_points), FOREGROUND_TARGET_MIN), int(math.ceil(FOREGROUND_INLIER_QUANTILE * len(selected_points))))
    keep_ids = np.argsort(selected_radius, kind='stable')[:keep_count]
    keep_ids.sort()
    outlier_count = int(len(selected_points) - len(keep_ids))
    outlier_radius_limit = float(selected_radius[keep_ids].max())
    selected = source_subset(selected, keep_ids)
    if not FOREGROUND_TARGET_MIN <= len(selected.points) <= FOREGROUND_TARGET_MAX:
        raise RuntimeError(f'robust {SCENE} foreground filtering left the frozen capacity band: {len(selected.points)}')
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
        raise RuntimeError(f'non-finite {SCENE} anchor geometry')
    return (raw_count, points, rgb, normals, native_spacing, voxel, minimum_open3d_voxel, downsampling_method, outlier_count, outlier_radius_limit, np.stack(centers))

def shell_samples(foreground_xyz: np.ndarray, camera_centers: np.ndarray) -> tuple[dict[str, np.ndarray], dict]:
    center = np.median(foreground_xyz.astype(np.float64), axis=0)
    point_radii = np.linalg.norm(foreground_xyz.astype(np.float64) - center[None], axis=1)
    point_radius = float(np.quantile(point_radii, SHELL_POINT_RADIUS_QUANTILE))
    point_radius_max = float(point_radii.max())
    camera_radius = float(np.linalg.norm(camera_centers - center[None], axis=1).max())
    scene_extent = float(max(np.quantile(point_radii, 0.95), camera_radius))
    radius = SHELL_RADIUS_MULTIPLIER * max(point_radius, camera_radius)
    radius_to_scene_extent = radius / max(scene_extent, 1e-12)
    if radius_to_scene_extent > SHELL_MAX_RADIUS_TO_SCENE_EXTENT:
        raise RuntimeError(f'{SCENE} background sphere is inflated by residual geometry outliers: radius/extent={radius_to_scene_extent:.6f}')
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
            raise RuntimeError(f'camera {view_id} is not inside the {SCENE} background sphere')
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
        if ordinal == 1 or ordinal % 50 == 0 or ordinal == len(FIT_IDS):
            print(json.dumps({'stage': 'background_seed_accumulation', 'processed_views': ordinal, 'total_views': len(FIT_IDS)}), flush=True)
    keep = count >= SHELL_MIN_SUPPORT
    support = count[keep]
    if len(support) < 10000:
        raise RuntimeError(f'{SCENE} background sphere has too few supported cells: {len(support)}')
    direction = direction_sum[keep] / support[:, None]
    direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-12)
    rgb = np.clip(np.rint(rgb_sum[keep] / support[:, None]), 0, 255).astype(np.uint8)
    arrays = {'xyz': (center[None] + radius * direction).astype(np.float32), 'rgb': rgb, 'normal': (-direction).astype(np.float32), 'confidence': np.minimum(1.0, support / 8.0).astype(np.float32), 'support': support.astype(np.int32), 'frozen': np.asarray(False), 'source_kind': np.full(len(support), 2, dtype=np.uint8)}
    metadata = {'kind': 'far-field spherical free/background initialization', 'count': int(len(support)), 'center_model_units': center.tolist(), 'radius_model_units': radius, 'radius_to_scene_extent': radius_to_scene_extent, 'point_radius_quantile': SHELL_POINT_RADIUS_QUANTILE, 'point_radius_quantile_model_units': point_radius, 'point_radius_max_model_units': point_radius_max, 'camera_radius_max_model_units': camera_radius, 'longitude_bins': SHELL_LONGITUDE_BINS, 'latitude_bins': SHELL_LATITUDE_BINS, 'pixel_stride_at_rgb1600': SHELL_PIXEL_STRIDE, 'minimum_support': SHELL_MIN_SUPPORT, 'centers_trainable': True, 'topology_trainable': True, 'residual_derived': False}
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
            print(scene_text('GAUGELOCK MIPNERF360 @SCENE_UPPER@ ANCHOR PREPARATION: EXISTING PASS'))
            return
    if ANCHOR_ROOT.exists() and any(ANCHOR_ROOT.iterdir()):
        raise SystemExit(f'STOP: refusing to overwrite nonempty anchor output: {ANCHOR_ROOT}')
    if not GEOMETRY_PROVENANCE.is_file():
        raise SystemExit(f'STOP: missing geometry provenance: {GEOMETRY_PROVENANCE}')
    provenance = json.loads(GEOMETRY_PROVENANCE.read_text())
    geometry_ply = Path(provenance.get('selected_geometry', ''))
    if provenance.get('status') != 'pass' or provenance.get('scene') != SCENE or provenance.get('source_kind') != 'colmap_dense_fused_full_scene' or (provenance.get('heldout_images_used_for_geometry') is not True) or (provenance.get('strict_heldout_nvs_claim') is not False) or (not geometry_ply.is_file()) or (sha256(geometry_ply) != provenance.get('selected_geometry_sha256')):
        raise SystemExit('STOP: dense COLMAP geometry provenance failed integrity checks')
    ANCHOR_ROOT.mkdir(parents=True, exist_ok=True)
    raw_count, xyz, rgb, normal, spacing, voxel, minimum_voxel, downsampling_method, outlier_count, outlier_radius_limit, camera_centers = downsample_and_normalize(geometry_ply)
    foreground_arrays = {'xyz': xyz, 'rgb': rgb, 'normal': normal, 'confidence': np.ones(len(xyz), dtype=np.float32), 'support': np.ones(len(xyz), dtype=np.int32), 'frozen': np.asarray(True), 'source_index': np.arange(len(xyz), dtype=np.int64)}
    save_npz_atomic(FOREGROUND_ANCHORS, **foreground_arrays)
    background_arrays, background_metadata = shell_samples(xyz, camera_centers)
    save_npz_atomic(BACKGROUND_SEEDS, **background_arrays)
    center = np.median(xyz.astype(np.float64), axis=0)
    radius95 = np.quantile(np.linalg.norm(xyz.astype(np.float64) - center[None], axis=1), 0.95)
    scene_extent = float(max(radius95, np.linalg.norm(camera_centers - center[None], axis=1).max()))
    result = {'schema': scene_text('gaugelock.mipnerf360.@SCENE_LOWER@.anchor_preparation.v4'), 'status': 'pass', 'scene': SCENE, 'view_scope': scene_text('@FIT_COUNT@ fit views; @TEST_COUNT@ held-out views excluded from fitting and shell initialization'), 'foreground': {'source': provenance['source_kind'], 'raw_ply': str(geometry_ply), 'raw_ply_sha256': sha256(geometry_ply), 'provenance_record': str(GEOMETRY_PROVENANCE), 'provenance_record_sha256': sha256(GEOMETRY_PROVENANCE), 'raw_count': int(raw_count), 'anchor_count': int(len(xyz)), 'voxel_size_model_units': float(voxel), 'open3d_minimum_voxel_size_model_units': float(minimum_voxel), 'downsampling_method': downsampling_method, 'outlier_filter_quantile': FOREGROUND_INLIER_QUANTILE, 'outlier_count_removed': outlier_count, 'outlier_radius_limit_model_units': outlier_radius_limit, 'estimated_native_spacing_model_units': float(spacing), 'centers_frozen': True}, 'background': background_metadata, 'scene_extent_model_units': scene_extent, 'initial_residual_seeding': False, 'online_residual_births': False}
    write_json(ANCHOR_RESULT, result)
    lock = {'schema': scene_text('gaugelock.mipnerf360.@SCENE_LOWER@.anchor_lock.v4'), 'status': 'frozen', 'scene': SCENE, 'view_count': VIEW_COUNT, 'fit_ids': FIT_IDS, 'heldout_ids': HELDOUT_IDS, 'heldout_rgb_excluded_from_fitting': True, 'heldout_nvs_claim': HELDOUT_NVS_CLAIM, 'transductive_geometry': TRANSDUCTIVE_GEOMETRY, 'geometry_source_kind': provenance['source_kind'], 'geometry_provenance_sha256': sha256(GEOMETRY_PROVENANCE), 'foreground_sha256': sha256(FOREGROUND_ANCHORS), 'background_seed_sha256': sha256(BACKGROUND_SEEDS), 'foreground_count': int(len(xyz)), 'background_seed_count': int(len(background_arrays['xyz'])), 'foreground_outlier_filter_quantile': FOREGROUND_INLIER_QUANTILE, 'foreground_outlier_count_removed': outlier_count, 'background_radius_to_scene_extent': background_metadata['radius_to_scene_extent'], 'foreground_centers_trainable': False, 'foreground_trainable': ['appearance', 'opacity', 'scale', 'rotation'], 'background_trainable': ['center', 'appearance', 'opacity', 'scale', 'rotation'], 'background_topology': ['clone', 'split', 'prune'], 'background_residual_births': False, 'scene_extent_model_units': scene_extent, 'normal_estimation': {'method': 'Open3D hybrid-radius local PCA', 'radius_model_units': float(max(3.0 * voxel, 6.0 * spacing)), 'max_nn': 32}}
    write_json(ANCHOR_LOCK, lock)
    print(json.dumps(result, indent=2))
    print(json.dumps(lock, indent=2))
    print(scene_text('GAUGELOCK MIPNERF360 @SCENE_UPPER@ ANCHOR PREPARATION: PASS'))
if __name__ == '__main__':
    main()
