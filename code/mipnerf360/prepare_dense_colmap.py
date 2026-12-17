# Consolidated from GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/prepare_dense_colmap.py
from __future__ import annotations
from protocol import scene_text
import json
import shutil
import struct
from pathlib import Path
from PIL import Image
from harness_utils import sha256, write_json
from protocol import DENSE_FUSED_MIN_VERTICES, DENSE_FUSED_PLY, DENSE_WORKSPACE, FIT_IDS, SCALED_SPARSE_MODEL, GEOMETRY_PROVENANCE, GEOMETRY_ROOT, HELDOUT_IDS, SCENE, SOURCE_COLMAP, SOURCE_IMAGES, VIEW_COUNT
CAMERA_PARAMETER_COUNTS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}

def read_exact(handle, size: int) -> bytes:
    value = handle.read(size)
    if len(value) != size:
        raise RuntimeError('truncated COLMAP images.bin')
    return value

def read_c_string(handle) -> str:
    chunks = []
    while True:
        byte = read_exact(handle, 1)
        if byte == b'\x00':
            return b''.join(chunks).decode('utf8')
        chunks.append(byte)

def registered_images(path: Path) -> list[tuple[int, str]]:
    rows = []
    with path.open('rb') as handle:
        count = struct.unpack('<Q', read_exact(handle, 8))[0]
        for _ in range(count):
            raw = struct.unpack('<i7di', read_exact(handle, struct.calcsize('<i7di')))
            image_id = int(raw[0])
            name = read_c_string(handle)
            points = struct.unpack('<Q', read_exact(handle, 8))[0]
            read_exact(handle, int(points) * struct.calcsize('<ddq'))
            rows.append((image_id, name))
    return rows

def image_headers(path: Path) -> list[tuple[int, str]]:
    rows = []
    with path.open('rb') as handle:
        count = struct.unpack('<Q', read_exact(handle, 8))[0]
        for _ in range(count):
            raw = struct.unpack('<i7di', read_exact(handle, struct.calcsize('<i7di')))
            name = read_c_string(handle)
            points = struct.unpack('<Q', read_exact(handle, 8))[0]
            read_exact(handle, int(points) * struct.calcsize('<ddq'))
            rows.append((int(raw[-1]), name))
    return rows

def read_cameras(path: Path) -> list[dict]:
    rows = []
    with path.open('rb') as handle:
        count = struct.unpack('<Q', read_exact(handle, 8))[0]
        for _ in range(count):
            camera_id, model_id, width, height = struct.unpack('<iiQQ', read_exact(handle, struct.calcsize('<iiQQ')))
            if model_id not in CAMERA_PARAMETER_COUNTS:
                raise RuntimeError(f'unsupported COLMAP camera model id: {model_id}')
            parameter_count = CAMERA_PARAMETER_COUNTS[model_id]
            params = list(struct.unpack('<' + 'd' * parameter_count, read_exact(handle, 8 * parameter_count)))
            rows.append({'camera_id': camera_id, 'model_id': model_id, 'width': int(width), 'height': int(height), 'params': params})
    return rows

def scale_full_sparse_model(source: Path, destination: Path) -> None:
    cameras = read_cameras(source / 'cameras.bin')
    camera_by_id = {row['camera_id']: row for row in cameras}
    scales: dict[int, tuple[float, float, int, int]] = {}
    for camera_id, name in image_headers(source / 'images.bin'):
        camera = camera_by_id[camera_id]
        image_path = SOURCE_IMAGES / name
        if not image_path.is_file():
            raise RuntimeError(f'missing repository benchmark image for dense MVS: {name}')
        with Image.open(image_path) as image:
            width, height = image.size
        value = (width / camera['width'], height / camera['height'], width, height)
        previous = scales.setdefault(camera_id, value)
        if previous != value:
            raise RuntimeError(f'camera {camera_id} has inconsistent repository-image dimensions')
    temporary = destination.with_name(destination.name + '.tmp')
    if temporary.exists():
        raise RuntimeError(f'stale temporary scaled model exists: {temporary}')
    temporary.mkdir(parents=True)
    with (temporary / 'cameras.bin').open('wb') as output:
        output.write(struct.pack('<Q', len(cameras)))
        for camera in cameras:
            camera_id = camera['camera_id']
            model_id = camera['model_id']
            params = camera['params']
            scale_x, scale_y, width, height = scales[camera_id]
            if model_id == 0:
                focal, cx, cy = params
                model_id = 1
                scaled = [focal * scale_x, focal * scale_y, cx * scale_x, cy * scale_y]
            elif model_id == 1:
                fx, fy, cx, cy = params
                scaled = [fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y]
            else:
                raise RuntimeError(f'Mip-NeRF 360 dense input must be PINHOLE/SIMPLE_PINHOLE, found model id {model_id}')
            output.write(struct.pack('<iiQQ', camera_id, model_id, width, height))
            output.write(struct.pack('<' + 'd' * len(scaled), *scaled))
    with (source / 'images.bin').open('rb') as input_handle, (temporary / 'images.bin').open('wb') as output:
        count_raw = read_exact(input_handle, 8)
        output.write(count_raw)
        count = struct.unpack('<Q', count_raw)[0]
        for _ in range(count):
            header = read_exact(input_handle, struct.calcsize('<i7di'))
            camera_id = struct.unpack('<i7di', header)[-1]
            output.write(header)
            name_bytes = []
            while True:
                byte = read_exact(input_handle, 1)
                name_bytes.append(byte)
                if byte == b'\x00':
                    break
            output.write(b''.join(name_bytes))
            points_raw = read_exact(input_handle, 8)
            output.write(points_raw)
            point_count = struct.unpack('<Q', points_raw)[0]
            scale_x, scale_y, _, _ = scales[camera_id]
            for _ in range(point_count):
                x, y, point_id = struct.unpack('<ddq', read_exact(input_handle, 24))
                output.write(struct.pack('<ddq', x * scale_x, y * scale_y, point_id))
    shutil.copy2(source / 'points3D.bin', temporary / 'points3D.bin')
    temporary.replace(destination)

def ply_vertex_count(path: Path) -> int:
    count = None
    with path.open('rb') as handle:
        if handle.readline().strip() != b'ply':
            raise RuntimeError('COLMAP fusion output is not PLY')
        for _ in range(10000):
            raw = handle.readline()
            if not raw:
                break
            line = raw.decode('ascii', errors='strict').strip()
            if line.startswith('element vertex '):
                count = int(line.split()[2])
            if line == 'end_header':
                break
    if count is None or count <= 0:
        raise RuntimeError('COLMAP fused PLY has no positive vertex count')
    return count

def validate_existing() -> dict | None:
    if not GEOMETRY_PROVENANCE.is_file() or not DENSE_FUSED_PLY.is_file():
        return None
    record = json.loads(GEOMETRY_PROVENANCE.read_text())
    if record.get('status') == 'pass' and record.get('scene') == SCENE and (record.get('source_kind') == 'colmap_dense_fused_full_scene') and (record.get('fit_view_count') == len(FIT_IDS)) and (record.get('heldout_view_count') == len(HELDOUT_IDS)) and (record.get('heldout_images_used_for_geometry') is True) and (sha256(DENSE_FUSED_PLY) == record.get('selected_geometry_sha256')) and (ply_vertex_count(DENSE_FUSED_PLY) == record.get('vertex_count')):
        return record
    return None

def main() -> None:
    existing = validate_existing()
    if existing is not None:
        print(json.dumps(existing, indent=2))
        print('GAUGELOCK MIPNERF360 DENSE COLMAP: EXISTING PASS')
        return
    try:
        import pycolmap
    except ImportError as error:
        raise SystemExit('STOP: pycolmap 3.13.0 is required; rerun run_prepare.sh so it can be installed.') from error
    required_api = ('undistort_images', 'patch_match_stereo', 'stereo_fusion')
    missing_api = [name for name in required_api if not hasattr(pycolmap, name)]
    if missing_api:
        raise RuntimeError(f'installed pycolmap lacks dense CUDA API: {missing_api}')
    source_rows = sorted(registered_images(SOURCE_COLMAP / 'images.bin'), key=lambda x: Path(x[1]).name)
    if len(source_rows) != VIEW_COUNT:
        raise RuntimeError(f'expected {VIEW_COUNT} registered images, found {len(source_rows)}')
    all_names = [row[1] for row in source_rows]
    fit_names = [all_names[index] for index in FIT_IDS]
    heldout_names = [all_names[index] for index in HELDOUT_IDS]
    GEOMETRY_ROOT.mkdir(parents=True, exist_ok=True)
    fit_names_path = GEOMETRY_ROOT / 'FIT_IMAGE_NAMES.txt'
    heldout_names_path = GEOMETRY_ROOT / 'HELDOUT_IMAGE_NAMES.txt'
    fit_names_path.write_text('\n'.join(fit_names) + '\n')
    heldout_names_path.write_text('\n'.join(heldout_names) + '\n')
    if not (SCALED_SPARSE_MODEL / 'images.bin').is_file():
        if SCALED_SPARSE_MODEL.exists():
            raise RuntimeError(f'incomplete scaled full-scene model exists: {SCALED_SPARSE_MODEL}')
        scale_full_sparse_model(SOURCE_COLMAP, SCALED_SPARSE_MODEL)
    scaled_rows = registered_images(SCALED_SPARSE_MODEL / 'images.bin')
    if len(scaled_rows) != VIEW_COUNT or {name for _, name in scaled_rows} != set(all_names):
        raise RuntimeError('scaled full-scene COLMAP model differs from the official view set')
    if not (DENSE_WORKSPACE / 'stereo/patch-match.cfg').is_file():
        DENSE_WORKSPACE.mkdir(parents=True, exist_ok=True)
        undistort_options = pycolmap.UndistortCameraOptions()
        undistort_options.max_image_size = 1600
        print(json.dumps({'stage': 'pycolmap_undistort_images', 'views': VIEW_COUNT}), flush=True)
        pycolmap.undistort_images(output_path=str(DENSE_WORKSPACE), input_path=str(SCALED_SPARSE_MODEL), image_path=str(SOURCE_IMAGES), output_type='COLMAP', undistort_options=undistort_options)
    if not DENSE_FUSED_PLY.is_file():
        depth_map_root = DENSE_WORKSPACE / 'stereo/depth_maps'
        geometric_depth_maps = sorted(depth_map_root.glob('*.geometric.bin'))
        patchmatch_complete = len(geometric_depth_maps) == VIEW_COUNT
        patch_options = pycolmap.PatchMatchOptions()
        patch_options.geom_consistency = True
        patch_options.gpu_index = '0'
        patch_options.max_image_size = 1600
        patch_options.cache_size = 16.0
        if patchmatch_complete:
            print(json.dumps({'stage': 'pycolmap_patch_match_stereo', 'status': 'existing_complete', 'geometric_depth_maps': len(geometric_depth_maps)}), flush=True)
        else:
            print(json.dumps({'stage': 'pycolmap_patch_match_stereo', 'status': 'run', 'gpu_index': 0, 'existing_geometric_depth_maps': len(geometric_depth_maps)}), flush=True)
            pycolmap.patch_match_stereo(workspace_path=str(DENSE_WORKSPACE), workspace_format='COLMAP', options=patch_options)
            geometric_depth_maps = sorted(depth_map_root.glob('*.geometric.bin'))
            if len(geometric_depth_maps) != VIEW_COUNT:
                raise RuntimeError(f'COLMAP PatchMatch did not produce exactly {VIEW_COUNT} geometric depth maps: found {len(geometric_depth_maps)}')
        temporary = DENSE_FUSED_PLY.with_name(DENSE_FUSED_PLY.stem + '.tmp.ply')
        fusion_options = pycolmap.StereoFusionOptions()
        fusion_options.max_image_size = 1600
        fusion_options.cache_size = 16.0
        fusion_options.min_num_pixels = 5
        print(json.dumps({'stage': 'pycolmap_stereo_fusion'}), flush=True)
        pycolmap.stereo_fusion(output_path=str(temporary), workspace_path=str(DENSE_WORKSPACE), workspace_format='COLMAP', input_type='geometric', options=fusion_options)
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise RuntimeError('COLMAP stereo fusion did not produce a point cloud')
        temporary.replace(DENSE_FUSED_PLY)
    vertex_count = ply_vertex_count(DENSE_FUSED_PLY)
    if vertex_count < DENSE_FUSED_MIN_VERTICES:
        raise RuntimeError(f'dense fused cloud is unexpectedly small: {vertex_count} vertices')
    record = {'schema': 'gaugelock.mipnerf360.dense_colmap_geometry.v4', 'status': 'pass', 'scene': SCENE, 'source_kind': 'colmap_dense_fused_full_scene', 'selected_geometry': str(DENSE_FUSED_PLY), 'selected_geometry_sha256': sha256(DENSE_FUSED_PLY), 'selected_geometry_size_bytes': DENSE_FUSED_PLY.stat().st_size, 'vertex_count': vertex_count, 'minimum_vertex_guard': DENSE_FUSED_MIN_VERTICES, 'fit_view_count': len(FIT_IDS), 'heldout_view_count': len(HELDOUT_IDS), 'fit_image_names_sha256': sha256(fit_names_path), 'heldout_image_names_sha256': sha256(heldout_names_path), 'heldout_images_used_for_geometry': True, 'strict_heldout_nvs_claim': False, 'transductive_geometry': True, 'poisson_mesh_used': False, 'monomvsnet_used': False, 'dense_pipeline': ['pycolmap.undistort_images', 'pycolmap.patch_match_stereo', 'pycolmap.stereo_fusion'], 'pycolmap_version': str(pycolmap.__version__), 'max_image_size': 1600, 'dense_input_images': 'pinned repository benchmark-resolution images', 'source_repository_image_directory': f'{SCENE}/images', 'second_image_downsample_applied': False, 'sparse_intrinsics_and_points2d_scaled_to_repository_images': True, 'geometric_consistency': True, 'stereo_fusion_min_num_pixels': 5}
    write_json(GEOMETRY_PROVENANCE, record)
    print(json.dumps(record, indent=2))
    print('GAUGELOCK MIPNERF360 DENSE COLMAP: PASS')
if __name__ == '__main__':
    main()
