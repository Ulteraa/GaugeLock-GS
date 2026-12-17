# Consolidated from GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/train_reconstruction.py
from __future__ import annotations
from protocol import scene_text
import argparse
import hashlib
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from tqdm import trange
from anchor_io import load_free_anchor_arrays
from free_2dgs import Free2DGS, PARAMETER_NAMES
from harness_utils import append_jsonl, gradient_norm, load_json, sha256, write_json
from hybrid_render import evaluate_reconstruction_views, render_unified
from protocol import ALL_IDS, ANCHOR_LOCK, BACKGROUND_SEEDS, CACHE_ROOT, CHECKPOINT_SCHEMA, CHECKPOINT_STEPS, COLOR_LR, CONTACT_IDS, DENSIFY_FROM_STEP, DENSIFY_GRAD_FLOOR, DENSIFY_GRAD_QUANTILE, DENSIFY_INTERVAL, DENSIFY_MAX_NEW_PER_EVENT, DENSIFY_UNTIL_STEP, EXPERIMENT_SCHEMA, FOREGROUND_ANCHORS, FREE_CENTER_LR_FINAL_RELATIVE, FREE_CENTER_LR_INITIAL_RELATIVE, FREE_MAX_PRIMITIVES, GEOMETRY_PROVENANCE, FIT_IDS, HELDOUT_NVS_CLAIM, HELDOUT_IDS, INITIAL_RESIDUAL_SEED_ENABLED, LAMBDA_DSSIM, LAMBDA_SCALE, LATEST_CHECKPOINT, MAX_RGB_LONG_EDGE, MATCHED_HELDOUT_STEP, MILESTONE_STEPS, OPACITY_LR, ONLINE_RESIDUAL_BIRTHS_ENABLED, PERCENT_DENSE, PREPARED_SCENE, PRUNE_FROM_STEP, PRUNE_GRACE_STEPS, PRUNE_OPACITY_THRESHOLD, ROTATION_LR, RUN_OUTPUT, SCENE, SCALE_LR, SEED, SH_DEGREE, TRAINING_STEPS, TOPOLOGY_EXECUTION_GATE_STEP, TRANSDUCTIVE_GEOMETRY, VIEW_COUNT
from mipnerf360_data import load_mipnerf360_scene
from visibility import trusted_visibility_cache
from gaugelock.bounded import BoundedAnchorControl
from gaugelock.camera import to_raster_camera
from gaugelock.data import compose_target
from gaugelock.metrics import ssim_value
from gaugelock.model import AnchorArrays, load_anchor_arrays
from gaugelock.precompute import compute_base_quaternion, compute_base_scale
from gaugelock.renderer import FrozenSurfelRasterizer
from gaugelock.utils import set_seed

def slice_arrays(arrays: AnchorArrays, selector: slice | np.ndarray) -> AnchorArrays:
    return AnchorArrays(xyz=np.asarray(arrays.xyz[selector]).copy(), rgb=np.asarray(arrays.rgb[selector]).copy(), normal=np.asarray(arrays.normal[selector]).copy(), confidence=np.asarray(arrays.confidence[selector]).copy(), support=np.asarray(arrays.support[selector]).copy())

def tensor_fingerprint(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        flat = tensor.detach().reshape(-1)
        for start in range(0, flat.numel(), 1000000):
            digest.update(flat[start:start + 1000000].cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

def export_anchor_ply(path: Path, arrays: AnchorArrays) -> None:
    from plyfile import PlyData, PlyElement
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(arrays.xyz)
    vertices = np.empty(count, dtype=[('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    for index, name in enumerate(('x', 'y', 'z')):
        vertices[name] = arrays.xyz[:, index]
    for index, name in enumerate(('nx', 'ny', 'nz')):
        vertices[name] = arrays.normal[:, index]
    for index, name in enumerate(('red', 'green', 'blue')):
        vertices[name] = arrays.rgb[:, index]
    temporary = path.with_suffix(path.suffix + '.tmp')
    PlyData([PlyElement.describe(vertices, 'vertex')], text=False).write(temporary)
    temporary.replace(path)
TRUSTED_STATE_NAMES = ('log_scale_delta', 'angle', 'total_opacity_logit', 'mix_logits', 'sh_coeffs', 'xyz_delta')

def save_resume_checkpoint(path: Path, *, step: int, trusted_model: BoundedAnchorControl, free_model: Free2DGS, trusted_optimizer: torch.optim.Optimizer, free_optimizer: torch.optim.Optimizer, rng: np.random.Generator, topology_events: list[dict], runtime_state: dict, input_hashes: dict[str, str], metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema': CHECKPOINT_SCHEMA, 'experiment_schema': EXPERIMENT_SCHEMA, 'step': int(step), 'sh_degree': SH_DEGREE, 'trusted_count': trusted_model.num_anchors, 'free_count': free_model.num_primitives, 'trusted_model': {name: getattr(trusted_model, name).detach().cpu() for name in TRUSTED_STATE_NAMES}, 'free_model': {name: getattr(free_model, name).detach().cpu() for name in PARAMETER_NAMES}, 'free_source_kind': free_model.source_kind.detach().cpu(), 'free_generation': free_model.generation.detach().cpu(), 'free_topology_step': free_model.topology_step.detach().cpu(), 'free_grad_accum': free_model.grad_accum.detach().cpu(), 'free_grad_denom': free_model.grad_denom.detach().cpu(), 'free_max_radii': free_model.max_radii.detach().cpu(), 'free_scale_reference_log': free_model.scale_reference_log.detach().cpu(), 'free_scene_extent': float(free_model.scene_extent), 'trusted_optimizer': trusted_optimizer.state_dict(), 'free_optimizer': free_optimizer.state_dict(), 'numpy_rng_state': rng.bit_generator.state, 'python_rng_state': random.getstate(), 'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state_all': torch.cuda.get_rng_state_all(), 'topology_events': topology_events, 'runtime_state': runtime_state, 'input_hashes': input_hashes, 'metadata': metadata}
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)

def load_resume_model_state(path: Path, *, device: torch.device, trusted_model: BoundedAnchorControl, free_model: Free2DGS, input_hashes: dict[str, str]) -> dict:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get('schema') != CHECKPOINT_SCHEMA:
        raise RuntimeError('resume checkpoint schema mismatch')
    if checkpoint.get('experiment_schema') != EXPERIMENT_SCHEMA:
        raise RuntimeError('resume checkpoint experiment mismatch')
    if checkpoint.get('input_hashes') != input_hashes:
        raise RuntimeError('resume checkpoint input hashes mismatch')
    if int(checkpoint.get('sh_degree', -1)) != SH_DEGREE:
        raise RuntimeError('resume checkpoint SH degree mismatch')
    if int(checkpoint.get('trusted_count', -1)) != trusted_model.num_anchors:
        raise RuntimeError('resume checkpoint trusted-count mismatch')
    with torch.no_grad():
        for name in TRUSTED_STATE_NAMES:
            destination = getattr(trusted_model, name)
            value = checkpoint['trusted_model'][name]
            if tuple(value.shape) != tuple(destination.shape):
                raise RuntimeError(f'resume trusted-state mismatch: {name}')
            destination.copy_(value.to(device=device, dtype=destination.dtype))
    free_count = int(checkpoint.get('free_count', -1))
    if free_count <= 0 or free_count > FREE_MAX_PRIMITIVES:
        raise RuntimeError('resume checkpoint free-count is invalid')
    for name in PARAMETER_NAMES:
        value = checkpoint['free_model'][name]
        if not torch.is_tensor(value) or len(value) != free_count:
            raise RuntimeError(f'resume free-state mismatch: {name}')
        setattr(free_model, name, torch.nn.Parameter(value.to(device=device, dtype=torch.float32).contiguous()))
    buffer_specs = {'source_kind': ('free_source_kind', torch.uint8), 'generation': ('free_generation', torch.uint8), 'topology_step': ('free_topology_step', torch.int32), 'grad_accum': ('free_grad_accum', torch.float32), 'grad_denom': ('free_grad_denom', torch.float32), 'max_radii': ('free_max_radii', torch.float32)}
    for destination_name, (source_name, dtype) in buffer_specs.items():
        value = checkpoint[source_name]
        if not torch.is_tensor(value) or len(value) != free_count:
            raise RuntimeError(f'resume free-buffer mismatch: {destination_name}')
        setattr(free_model, destination_name, value.to(device=device, dtype=dtype).contiguous())
    free_model.scale_reference_log = checkpoint['free_scale_reference_log'].to(device=device, dtype=torch.float32)
    free_model.scene_extent = float(checkpoint['free_scene_extent'])
    return checkpoint

def restore_rng_state(checkpoint: dict) -> np.random.Generator:
    rng = np.random.default_rng()
    rng.bit_generator.state = checkpoint['numpy_rng_state']
    random.setstate(checkpoint['python_rng_state'])
    torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
    torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng_state_all']])
    return rng

def main() -> None:
    parser = argparse.ArgumentParser(description=scene_text('Mip-NeRF 360 @SCENE_TITLE@ full-scene DenseCOLMAP NoBirth transductive held-out run'))
    parser.add_argument('--output', type=Path, default=RUN_OUTPUT)
    parser.add_argument('--resume', choices=('auto', 'never', 'require'), default='auto', help='resume from the latest atomic milestone checkpoint')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('STOP: CUDA is required')
    if args.output.resolve() != RUN_OUTPUT.resolve():
        raise SystemExit(f'STOP: output must be exactly {RUN_OUTPUT}')
    output = args.output.resolve()
    output_nonempty = output.exists() and any(output.iterdir())
    resume_requested = output_nonempty and args.resume in ('auto', 'require')
    if output_nonempty and args.resume == 'never':
        raise SystemExit(f'STOP: refusing to overwrite nonempty output: {output}')
    if resume_requested and (not LATEST_CHECKPOINT.is_file()):
        raise SystemExit('STOP: output is nonempty but has no valid latest checkpoint; move the partial output aside before restarting')
    if not output_nonempty and args.resume == 'require':
        raise SystemExit(f'STOP: resume requested but output is empty: {output}')
    for path in (output, output / 'metrics', output / 'checkpoints'):
        path.mkdir(parents=True, exist_ok=True)
    set_seed(SEED)
    device = torch.device('cuda')
    if INITIAL_RESIDUAL_SEED_ENABLED or ONLINE_RESIDUAL_BIRTHS_ENABLED:
        raise RuntimeError('NoBirth control unexpectedly enables residual births')
    lock = load_json(ANCHOR_LOCK)
    if lock.get('status') != 'frozen' or sha256(FOREGROUND_ANCHORS) != lock.get('foreground_sha256') or sha256(BACKGROUND_SEEDS) != lock.get('background_seed_sha256'):
        raise RuntimeError(f'{SCENE} anchor lock mismatch')
    foreground_arrays = load_anchor_arrays(FOREGROUND_ANCHORS)
    free_arrays, free_kind = load_free_anchor_arrays(BACKGROUND_SEEDS)
    foreground_count = len(foreground_arrays.xyz)
    if foreground_count != int(lock['foreground_count']):
        raise RuntimeError(f'{SCENE} foreground count differs from its lock')
    if len(free_arrays.xyz) != int(lock['background_seed_count']):
        raise RuntimeError(f'{SCENE} background seed count differs from its lock')
    if not np.all(free_kind == 2):
        raise RuntimeError(f'{SCENE} free initialization must be far-field only')
    scene_extent = float(lock['scene_extent_model_units'])
    if not np.isfinite(scene_extent) or scene_extent <= 0:
        raise RuntimeError(f'invalid frozen {SCENE} scene extent')
    free_center_lr_initial = FREE_CENTER_LR_INITIAL_RELATIVE * scene_extent
    free_center_lr_final = FREE_CENTER_LR_FINAL_RELATIVE * scene_extent
    scene = load_mipnerf360_scene(PREPARED_SCENE, max_long_edge=MAX_RGB_LONG_EDGE, view_ids=ALL_IDS)
    if set(scene.views) != set(ALL_IDS):
        raise RuntimeError(scene_text('all @VIEW_COUNT@ @SCENE_TITLE@ RGB views were not loaded'))
    if set(FIT_IDS) & set(HELDOUT_IDS):
        raise RuntimeError('fit and held-out view sets overlap')
    cameras = {view_id: to_raster_camera(scene.views[view_id], device, znear=max(1e-06, scene_extent * 0.0001), zfar=scene_extent * 8.0) for view_id in ALL_IDS}
    anchor_sha = sha256(FOREGROUND_ANCHORS)
    anchor_geometry_tag = f'{anchor_sha[:12]}_n{len(foreground_arrays.xyz)}'
    anchor_xyz = torch.from_numpy(foreground_arrays.xyz).to(device=device)
    anchor_normal = torch.from_numpy(foreground_arrays.normal).to(device=device, dtype=torch.float32)
    anchor_base_scale = compute_base_scale(anchor_xyz, CACHE_ROOT / f'base_scale_{anchor_geometry_tag}.npy')
    anchor_base_q = compute_base_quaternion(anchor_normal, CACHE_ROOT / f'base_quaternion_{anchor_geometry_tag}.npy')
    background_sha = sha256(BACKGROUND_SEEDS)
    background_tag = f'{background_sha[:12]}_n{len(free_arrays.xyz)}'
    free_xyz = torch.from_numpy(free_arrays.xyz).to(device=device)
    free_base_scale = compute_base_scale(free_xyz, CACHE_ROOT / f'base_scale_{background_tag}.npy')
    free_normals = torch.from_numpy(free_arrays.normal).to(device=device, dtype=torch.float32)
    free_base_q = compute_base_quaternion(free_normals, CACHE_ROOT / f'base_quaternion_{background_tag}.npy')
    del free_xyz, free_normals
    trusted_model = BoundedAnchorControl(foreground_arrays, anchor_base_scale, components=1, alpha_init=0.03, scale_multiplier=1.0, sh_degree=SH_DEGREE, base_quaternion=anchor_base_q, device=device, radius_mm=0.0)
    free_model = Free2DGS(free_arrays, free_base_scale, free_base_q, source_kind=free_kind, sh_degree=SH_DEGREE, device=device)
    del (anchor_xyz, anchor_normal, anchor_base_scale, anchor_base_q, free_base_scale, free_base_q)
    trusted_geometry_before = tensor_fingerprint(trusted_model.xyz, trusted_model.xyz_delta)
    input_hashes = {'foreground_anchors': sha256(FOREGROUND_ANCHORS), 'background_free_seeds': sha256(BACKGROUND_SEEDS), 'anchor_lock': sha256(ANCHOR_LOCK), 'geometry_provenance': sha256(GEOMETRY_PROVENANCE)}
    resume_checkpoint = None
    if resume_requested:
        resume_checkpoint = load_resume_model_state(LATEST_CHECKPOINT, device=device, trusted_model=trusted_model, free_model=free_model, input_hashes=input_hashes)
        if resume_checkpoint.get('runtime_state', {}).get('trusted_geometry_before') != trusted_geometry_before:
            raise RuntimeError('resume checkpoint geometry reference mismatch')
    trusted_optimizer = trusted_model.optimizer(color_lr=COLOR_LR, opacity_lr=OPACITY_LR, scale_lr=SCALE_LR, angle_lr=ROTATION_LR, center_lr=0.0)
    free_optimizer = free_model.optimizer(color_lr=COLOR_LR, opacity_lr=OPACITY_LR, scale_lr=SCALE_LR, rotation_lr=ROTATION_LR, center_lr=free_center_lr_initial)
    if resume_checkpoint is not None:
        trusted_optimizer.load_state_dict(resume_checkpoint['trusted_optimizer'])
        free_optimizer.load_state_dict(resume_checkpoint['free_optimizer'])
    rasterizer = FrozenSurfelRasterizer(background=(0.0, 0.0, 0.0), allow_trainable_centers=True)
    trusted_visibility, visibility_record = trusted_visibility_cache(trusted_model.xyz, cameras, CACHE_ROOT / f"{scene_text('trusted_visibility_all@VIEW_COUNT@_')}{anchor_sha[:12]}_rgb1600.pt", margin=0.08)
    trace = output / 'metrics/training.jsonl'
    train_ids = np.asarray(FIT_IDS, dtype=np.int64)
    if resume_checkpoint is None:
        initial = evaluate_reconstruction_views(label='initial_contact', output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=CONTACT_IDS)
        write_json(output / 'metrics/initial_contact_metrics.json', initial)
        print(json.dumps({'stage': 'initial_contact', **initial['metrics']['aggregate']}), flush=True)
        topology_events = []
        rng = np.random.default_rng(SEED)
        first_trusted_appearance_gradient = None
        first_free_center_gradient = None
        first_free_center_update_norm = None
        previous_elapsed = 0.0
        previous_peak_vram = 0.0
        start_step = 1
        resume_count = 0
    else:
        initial_path = output / 'metrics/initial_contact_metrics.json'
        if not initial_path.is_file():
            raise RuntimeError('resume checkpoint is missing initial metrics')
        initial = load_json(initial_path)
        runtime_state = resume_checkpoint.get('runtime_state', {})
        topology_events = list(resume_checkpoint.get('topology_events', []))
        first_trusted_appearance_gradient = runtime_state.get('first_trusted_appearance_gradient')
        first_free_center_gradient = runtime_state.get('first_free_center_gradient')
        first_free_center_update_norm = runtime_state.get('first_free_center_update_norm')
        previous_elapsed = float(runtime_state.get('elapsed_seconds', 0.0))
        previous_peak_vram = float(runtime_state.get('peak_cuda_memory_gib', 0.0))
        start_step = int(resume_checkpoint['step']) + 1
        resume_count = int(runtime_state.get('resume_count', 0)) + 1
        if not 1 <= start_step <= TRAINING_STEPS + 1:
            raise RuntimeError('resume checkpoint step is outside the run budget')
        rng = restore_rng_state(resume_checkpoint)
        append_jsonl(trace, {'event': 'resume', 'resumed_from_step': start_step - 1, 'resume_count': resume_count})
        print(json.dumps({'stage': 'resume', 'resumed_from_step': start_step - 1, 'free_primitives': free_model.num_primitives}), flush=True)
    started = time.time()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    trusted_model.train()
    free_model.train()
    progress = trange(start_step, TRAINING_STEPS + 1, desc=scene_text('MipNeRF360 @SCENE_TITLE@ NoBirth train@FIT_COUNT@/test@TEST_COUNT@ 100K'))
    for step in progress:
        view_id = int(rng.choice(train_ids))
        trusted_ids = trusted_visibility[view_id].to(device=device, dtype=torch.long)
        trusted_optimizer.zero_grad(set_to_none=True)
        free_optimizer.zero_grad(set_to_none=True)
        free_center_lr = free_model.update_center_lr(free_optimizer, step=step, total_steps=TRAINING_STEPS, initial=free_center_lr_initial, final=free_center_lr_final)
        free_xyz_before_step = free_model.xyz.detach().clone() if step == 1 else None
        rendered = render_unified(trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, camera=cameras[view_id], trusted_ids=trusted_ids)
        prediction = rendered['rgb']
        target, _ = compose_target(scene.views[view_id], device, background=(0.0, 0.0, 0.0))
        l1 = (prediction - target).abs().mean()
        dssim = 1.0 - ssim_value(prediction.clamp(0, 1), target)
        trusted_regularization = trusted_model.regularization(trusted_ids, entropy_weight=0.0, scale_weight=LAMBDA_SCALE, angle_weight=0.0)
        free_regularization = free_model.regularization()
        loss = (1.0 - LAMBDA_DSSIM) * l1 + LAMBDA_DSSIM * dssim + trusted_regularization['total'] + free_regularization
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite unified hybrid loss')
        loss.backward()
        if first_trusted_appearance_gradient is None:
            first_trusted_appearance_gradient = gradient_norm((trusted_model.sh_coeffs, trusted_model.total_opacity_logit, trusted_model.log_scale_delta, trusted_model.angle))
            first_free_center_gradient = gradient_norm((free_model.xyz,))
            if not first_trusted_appearance_gradient > 0:
                raise RuntimeError('trusted appearance received zero gradient')
            if not first_free_center_gradient > 0:
                raise RuntimeError('free centers received zero gradient')
        trusted_count = int(rendered['trusted_count'])
        free_model.record_densification_stats(rendered['means2D'].grad[trusted_count:], rendered['radii'][trusted_count:])
        trusted_optimizer.step()
        free_optimizer.step()
        if step == 1:
            first_free_center_update_norm = float(torch.linalg.norm(free_model.xyz.detach() - free_xyz_before_step).cpu())
        trusted_model.project_center_offsets()
        with torch.no_grad():
            free_model.rotation_raw.copy_(torch.nn.functional.normalize(free_model.rotation_raw, dim=-1))
        if torch.count_nonzero(trusted_model.xyz_delta).item() != 0:
            raise RuntimeError('trusted center projection failed')
        event = None
        if DENSIFY_FROM_STEP <= step <= DENSIFY_UNTIL_STEP and step % DENSIFY_INTERVAL == 0:
            event = free_model.densify_and_prune(free_optimizer, current_step=step, grad_floor=DENSIFY_GRAD_FLOOR, grad_quantile=DENSIFY_GRAD_QUANTILE, max_new=DENSIFY_MAX_NEW_PER_EVENT, max_primitives=FREE_MAX_PRIMITIVES, prune_opacity=PRUNE_OPACITY_THRESHOLD, percent_dense=PERCENT_DENSE, allow_prune=step >= PRUNE_FROM_STEP, prune_grace_steps=PRUNE_GRACE_STEPS)
            event['step'] = step
            topology_events.append(event)
            print(json.dumps({'stage': 'topology', **event}), flush=True)
        if step == TOPOLOGY_EXECUTION_GATE_STEP and (not any((item['cloned'] + item['split'] > 0 for item in topology_events))):
            raise RuntimeError(scene_text('@SCENE_TITLE@ topology gate failed by step 5000: the movable background produced no clone/split candidates. Stop this run instead of spending the full 100K budget.'))
        row = {'step': step, 'view_id': view_id, 'loss': float(loss.detach()), 'l1': float(l1.detach()), 'dssim': float(dssim.detach()), 'trusted_visible': int(len(trusted_ids)), 'free_primitives': int(free_model.num_primitives), 'free_center_lr': free_center_lr, 'unified_alpha_mean': float(rendered['alpha'].mean().detach())}
        if step == 1 or step % 50 == 0 or event is not None:
            append_jsonl(trace, row)
        progress.set_postfix(loss=f"{row['loss']:.4f}", free=row['free_primitives'])
        del (rendered, prediction, target, l1, dssim, trusted_regularization, free_regularization, loss, trusted_ids)
        if step in set(MILESTONE_STEPS):
            metric = evaluate_reconstruction_views(label=f'contact_step_{step:06d}', output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=CONTACT_IDS)
            write_json(output / f'metrics/contact_{step:06d}.json', metric)
            print(json.dumps({'stage': 'contact_reconstruction_metrics', 'step': step, **metric['metrics']['aggregate']}), flush=True)
            if step == MATCHED_HELDOUT_STEP:
                matched = evaluate_reconstruction_views(label=f'heldout_step_{step:06d}', output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=HELDOUT_IDS, save_artifacts=False, diagnostic_components=False)
                write_json(output / f'metrics/HELDOUT_RGB_TRANSDUCTIVE_{step:06d}.json', matched)
                print(json.dumps({'stage': 'matched_transductive_heldout_metrics', 'step': step, **matched['metrics']['aggregate']}), flush=True)
            trusted_model.train()
            free_model.train()
            if step in set(CHECKPOINT_STEPS):
                elapsed_at_checkpoint = previous_elapsed + (time.time() - started)
                peak_at_checkpoint = max(previous_peak_vram, float(torch.cuda.max_memory_allocated() / 1024 ** 3))
                save_resume_checkpoint(LATEST_CHECKPOINT, step=step, trusted_model=trusted_model, free_model=free_model, trusted_optimizer=trusted_optimizer, free_optimizer=free_optimizer, rng=rng, topology_events=topology_events, runtime_state={'elapsed_seconds': elapsed_at_checkpoint, 'peak_cuda_memory_gib': peak_at_checkpoint, 'first_trusted_appearance_gradient': first_trusted_appearance_gradient, 'first_free_center_gradient': first_free_center_gradient, 'first_free_center_update_norm': first_free_center_update_norm, 'trusted_geometry_before': trusted_geometry_before, 'resume_count': resume_count}, input_hashes=input_hashes, metadata={'metric_scope': scene_text('@TEST_COUNT@ held-out @SCENE_TITLE@ views; every eighth registered image'), 'fit_view_count': len(FIT_IDS), 'heldout_view_count': len(HELDOUT_IDS), 'heldout_rgb_excluded_from_fitting': True, 'heldout_nvs_claim': HELDOUT_NVS_CLAIM, 'transductive_geometry': TRANSDUCTIVE_GEOMETRY, 'background_seed': 'far-field shell from fit views only', 'residual_births': False})
                checkpoint_index_path = output / 'checkpoints/CHECKPOINT_INDEX.json'
                checkpoint_steps = []
                if checkpoint_index_path.is_file():
                    checkpoint_steps = list(load_json(checkpoint_index_path).get('completed_steps', []))
                if step not in checkpoint_steps:
                    checkpoint_steps.append(step)
                write_json(checkpoint_index_path, {'schema': 'gaugelock.mipnerf360.densecolmap.nobirth_checkpoint_index.v4', 'latest_step': step, 'latest_checkpoint': str(LATEST_CHECKPOINT), 'completed_steps': checkpoint_steps})
                print(json.dumps({'stage': 'atomic_resume_checkpoint', 'step': step, 'path': str(LATEST_CHECKPOINT)}), flush=True)
    elapsed = previous_elapsed + (time.time() - started)
    peak_cuda_memory_gib = max(previous_peak_vram, float(torch.cuda.max_memory_allocated() / 1024 ** 3))
    contact = load_json(output / f'metrics/contact_{TRAINING_STEPS:06d}.json')
    full = evaluate_reconstruction_views(label='heldout_final', output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=HELDOUT_IDS, save_artifacts=False, diagnostic_components=False)
    write_json(output / 'metrics/HELDOUT_RGB_TRANSDUCTIVE.json', full)
    aggregate = full['metrics']['aggregate']
    matched_80k_path = output / f'metrics/HELDOUT_RGB_TRANSDUCTIVE_{MATCHED_HELDOUT_STEP:06d}.json'
    if not matched_80k_path.is_file():
        raise RuntimeError('matched 80K held-out metric record is missing')
    matched_80k = load_json(matched_80k_path)['metrics']['aggregate']
    training_reconstruction = evaluate_reconstruction_views(label='fit_views_final', output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=FIT_IDS, save_artifacts=False, diagnostic_components=False)
    write_json(output / 'metrics/FIT_VIEW_TRAINING_RECONSTRUCTION.json', training_reconstruction)
    training_aggregate = training_reconstruction['metrics']['aggregate']
    trusted_geometry_after = tensor_fingerprint(trusted_model.xyz, trusted_model.xyz_delta)
    expected_topology_steps = list(range(DENSIFY_FROM_STEP, DENSIFY_UNTIL_STEP + 1, DENSIFY_INTERVAL))
    checks = {scene_text('all_@VIEW_COUNT@_rgb_and_cameras_loaded'): set(scene.views) == set(ALL_IDS), 'fit_and_heldout_views_disjoint': not set(FIT_IDS) & set(HELDOUT_IDS), 'fit_view_count_exact': len(FIT_IDS) == VIEW_COUNT - len(range(0, VIEW_COUNT, 8)), 'heldout_view_count_exact': len(HELDOUT_IDS) == len(range(0, VIEW_COUNT, 8)), 'all_heldout_views_evaluated': int(aggregate['views']) == len(HELDOUT_IDS), 'all_fit_views_secondary_metric_recorded': int(training_aggregate['views']) == len(FIT_IDS), 'trusted_geometry_bitwise_unchanged': trusted_geometry_after == trusted_geometry_before, 'trusted_offsets_exactly_zero': torch.count_nonzero(trusted_model.xyz_delta).item() == 0, 'trusted_appearance_trainable': bool(first_trusted_appearance_gradient and first_trusted_appearance_gradient > 0), 'free_centers_trainable': bool(first_free_center_gradient and first_free_center_gradient > 0), 'free_centers_moved': bool(first_free_center_update_norm and first_free_center_update_norm > 0), 'densification_executed': any((event['cloned'] + event['split'] > 0 for event in topology_events)), 'single_depth_sorted_rasterization': True, 'image_space_locked_over_free_compositing_absent': True, 'metric_is_transductive_heldout_view_reconstruction': TRANSDUCTIVE_GEOMETRY, 'strict_heldout_nvs_claim_absent': not HELDOUT_NVS_CLAIM, 'foreground_anchor_file_preserved': sha256(FOREGROUND_ANCHORS) == anchor_sha, 'background_seed_file_preserved': sha256(BACKGROUND_SEEDS) == background_sha, 'paired_anchor_children_absent': True, 'residual_birth_population_absent': True, 'background_provenance_far_field_only': bool(torch.all(free_model.source_kind == 2)), 'initial_residual_seeding_disabled': not INITIAL_RESIDUAL_SEED_ENABLED, 'online_residual_births_disabled': not ONLINE_RESIDUAL_BIRTHS_ENABLED, 'background_cap_matches_v8': FREE_MAX_PRIMITIVES == 2500000, 'topology_horizon_matches_v8': DENSIFY_UNTIL_STEP == 50000, 'background_population_within_cap': free_model.num_primitives <= FREE_MAX_PRIMITIVES, 'all_topology_events_within_horizon': all((DENSIFY_FROM_STEP <= int(event['step']) <= DENSIFY_UNTIL_STEP for event in topology_events)), 'topology_event_schedule_exact': [int(event['step']) for event in topology_events] == expected_topology_steps, 'matched_80k_heldout_metric_recorded': int(matched_80k['views']) == len(HELDOUT_IDS), 'resumable_100k_checkpoint_recorded': LATEST_CHECKPOINT.is_file()}
    status = 'pass' if all(checks.values()) else 'fail'
    geometry_record = {'schema': 'gaugelock.mipnerf360.densecolmap.nobirth_anchor_only_geometry.v4', 'status': 'pass' if checks['trusted_geometry_bitwise_unchanged'] else 'fail', 'geometry_population': 'trusted Hugging Face COLMAP-derived anchors only', 'render_populations': ['trusted anchors', 'free far-field background'], 'free_background_excluded': True, 'trusted_count': trusted_model.num_anchors, 'free_count_excluded': free_model.num_primitives, 'trusted_centers_bitwise_unchanged': checks['trusted_geometry_bitwise_unchanged']}
    geometry_ply = output / scene_text('geometry/@SCENE_TITLE@_trusted_anchors_fixed.ply')
    export_anchor_ply(geometry_ply, foreground_arrays)
    geometry_record['mesh_lab_point_cloud'] = str(geometry_ply)
    write_json(output / 'ANCHOR_ONLY_GEOMETRY.json', geometry_record)
    result = {'schema': EXPERIMENT_SCHEMA, 'status': status, 'training_steps': TRAINING_STEPS, 'warm_start_pretraining_steps': 0, 'metric_name': 'transductive geometry-assisted held-out-view PSNR/SSIM', 'metric_scope': scene_text('@TEST_COUNT@ @SCENE_TITLE@ views held out by zero-based index modulo 8'), 'fit_view_count': len(FIT_IDS), 'heldout_view_count': len(HELDOUT_IDS), 'fit_ids': FIT_IDS, 'heldout_ids': HELDOUT_IDS, 'heldout_rgb_excluded_from_fitting': True, 'heldout_nvs_claim': HELDOUT_NVS_CLAIM, 'transductive_geometry': TRANSDUCTIVE_GEOMETRY, 'comparison_note': scene_text('Primary metrics evaluate the every-eighth-image RGB holdout, but the official full-scene COLMAP cameras/points and dense geometry use all @VIEW_COUNT@ images. This is transductive geometry-assisted held-out rendering, not strict leakage-free NVS.'), 'method': {'control_identity': 'scene-independent NoBirth transfer of the selected GaugeLock strategy', 'paired_anchor_children': None, 'residual_birth_population': None, 'background_initialization': 'fresh far-field shell from fit views only', 'renderer': 'one native depth-sorted 2DGS rasterization', 'trusted_geometry': 'immutable Hugging Face COLMAP-derived centers (rho=0)', 'geometry_source_kind': lock['geometry_source_kind'], 'transductive_geometry': TRANSDUCTIVE_GEOMETRY, 'trusted_trainable': ['SH3 appearance', 'opacity', 'scale', 'in-plane rotation'], 'unsupported_region': 'fully free 2DGS centers and topology', 'free_parameters': ['center', 'anisotropic_scale', 'rotation', 'opacity', 'SH3 appearance'], 'topology': ['clone', 'split', 'prune'], 'topology_schedule': {'from_step': DENSIFY_FROM_STEP, 'until_step': DENSIFY_UNTIL_STEP, 'interval': DENSIFY_INTERVAL, 'gradient_quantile': DENSIFY_GRAD_QUANTILE, 'gradient_floor': DENSIFY_GRAD_FLOOR, 'max_new_per_event': DENSIFY_MAX_NEW_PER_EVENT, 'prune_from_step': PRUNE_FROM_STEP, 'prune_opacity': PRUNE_OPACITY_THRESHOLD}, 'image_space_compositing': None}, 'populations': {'trusted_count': foreground_count, 'free_seed_count': len(free_arrays.xyz), 'free_warm_start_count': 0, 'free_final_count': free_model.num_primitives, 'free_capacity': FREE_MAX_PRIMITIVES, 'free_final_finite_lineage_count': int((free_model.source_kind == 1).sum().item()), 'free_final_far_field_lineage_count': int((free_model.source_kind == 2).sum().item()), 'finite_seed_count': int((free_kind == 1).sum()), 'far_field_seed_count': int((free_kind == 2).sum())}, 'warm_start': None, 'trusted_geometry_fingerprint_before': trusted_geometry_before, 'trusted_geometry_fingerprint_after': trusted_geometry_after, 'initial_contact_metrics': initial['metrics']['aggregate'], 'final_contact_metrics': contact['metrics']['aggregate'], 'heldout_rgb_transductive': aggregate, 'heldout_rgb_transductive_80k': matched_80k, 'fit_view_training_reconstruction': training_aggregate, 'checks': checks, 'topology_events': topology_events, 'elapsed_seconds': elapsed, 'peak_cuda_memory_gib': peak_cuda_memory_gib, 'resumed': resume_count > 0, 'resume_count': resume_count, 'trusted_visibility': visibility_record, 'first_trusted_appearance_gradient_norm': first_trusted_appearance_gradient, 'first_free_center_gradient_norm': first_free_center_gradient, 'first_free_center_update_norm': first_free_center_update_norm, 'outputs': {'checkpoint': str(LATEST_CHECKPOINT), 'checkpoint_index': str(output / 'checkpoints/CHECKPOINT_INDEX.json'), 'anchor_only_geometry': str(output / 'ANCHOR_ONLY_GEOMETRY.json'), 'mesh_lab_point_cloud': str(geometry_ply), 'per_view_metrics': str(output / 'metrics/HELDOUT_RGB_TRANSDUCTIVE.json'), 'matched_80k_per_view_metrics': str(matched_80k_path), 'fit_view_metrics': str(output / 'metrics/FIT_VIEW_TRAINING_RECONSTRUCTION.json'), 'geometry_provenance': str(GEOMETRY_PROVENANCE), 'contact_sheet': contact['contact_sheet']}}
    write_json(output / 'RUN_RESULT.json', result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"{scene_text('GAUGELOCK MIPNERF360 @SCENE_UPPER@ DENSECOLMAP V4.2 NOBIRTH TRAIN@FIT_COUNT@ TEST@TEST_COUNT@ 100K: ')}{status.upper()}")
if __name__ == '__main__':
    main()
