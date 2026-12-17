# Consolidated from GaugeLock_TnT_Ignatius_ResidualBirth100K_v8/GaugeLock_TnT_Ignatius_ResidualBirth100K_v8/train_reconstruction.py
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
from free_residual import Free2DGS, PARAMETER_NAMES
from harness_utils import append_jsonl, gradient_norm, load_json, sha256, write_json
from hybrid_render import evaluate_reconstruction_views, render_unified
from residual_births import concatenate_births, make_residual_births
from protocol import ANCHOR_LOCK, BACKGROUND_SEEDS, CACHE_ROOT, CHECKPOINT_SCHEMA, CHECKPOINT_STEPS, COLOR_LR, CONTACT_IDS, DENSIFY_FROM_STEP, DENSIFY_GRAD_FLOOR, DENSIFY_GRAD_QUANTILE, DENSIFY_INTERVAL, DENSIFY_MAX_NEW_PER_EVENT, DENSIFY_UNTIL_STEP, EXPERIMENT_SCHEMA, FOREGROUND_ANCHORS, FREE_CENTER_LR_FINAL_RELATIVE, FREE_CENTER_LR_INITIAL_RELATIVE, FREE_MAX_PRIMITIVES, FIT_IDS, INITIAL_BIRTH_ALPHA_THRESHOLD, INITIAL_BIRTH_ERROR_THRESHOLD, INITIAL_BIRTH_MAX_PER_VIEW, INITIAL_BIRTH_SCALE_PIXELS, INITIAL_BIRTH_STRIDE, INITIAL_RESIDUAL_SEED_ENABLED, LAMBDA_DSSIM, LAMBDA_SCALE, LATEST_CHECKPOINT, MAX_RGB_LONG_EDGE, MATCHED_RECONSTRUCTION_STEP, MILESTONE_STEPS, OPACITY_LR, ONLINE_RESIDUAL_BIRTHS_ENABLED, PERCENT_DENSE, PREPARED_SCENE, PRUNE_FROM_STEP, PRUNE_GRACE_STEPS, PRUNE_OPACITY_THRESHOLD, RESIDUAL_ALPHA_INIT, RESIDUAL_BIRTH_ALPHA_THRESHOLD, RESIDUAL_BIRTH_ERROR_THRESHOLD, RESIDUAL_BIRTH_FROM_STEP, RESIDUAL_BIRTH_INTERVAL, RESIDUAL_BIRTH_MAX_PER_EVENT, RESIDUAL_BIRTH_SCALE_PIXELS, RESIDUAL_BIRTH_STRIDE, RESIDUAL_BIRTH_UNTIL_STEP, ROTATION_LR, RUN_OUTPUT, SCALE_LR, SEED, SH_DEGREE, TRAINING_STEPS, TOPOLOGY_EXECUTION_GATE_STEP, VIEW_COUNT
from tnt_data import load_tnt_scene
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

def save_resume_checkpoint(path: Path, *, step: int, trusted_model: BoundedAnchorControl, free_model: Free2DGS, trusted_optimizer: torch.optim.Optimizer, free_optimizer: torch.optim.Optimizer, rng: np.random.Generator, topology_events: list[dict], residual_birth_events: list[dict], runtime_state: dict, input_hashes: dict[str, str], metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'schema': CHECKPOINT_SCHEMA, 'experiment_schema': EXPERIMENT_SCHEMA, 'step': int(step), 'sh_degree': SH_DEGREE, 'trusted_count': trusted_model.num_anchors, 'free_count': free_model.num_primitives, 'trusted_model': {name: getattr(trusted_model, name).detach().cpu() for name in TRUSTED_STATE_NAMES}, 'free_model': {name: getattr(free_model, name).detach().cpu() for name in PARAMETER_NAMES}, 'free_source_kind': free_model.source_kind.detach().cpu(), 'free_generation': free_model.generation.detach().cpu(), 'free_topology_step': free_model.topology_step.detach().cpu(), 'free_grad_accum': free_model.grad_accum.detach().cpu(), 'free_grad_denom': free_model.grad_denom.detach().cpu(), 'free_max_radii': free_model.max_radii.detach().cpu(), 'free_scale_reference_log': free_model.scale_reference_log.detach().cpu(), 'free_scene_extent': float(free_model.scene_extent), 'trusted_optimizer': trusted_optimizer.state_dict(), 'free_optimizer': free_optimizer.state_dict(), 'numpy_rng_state': rng.bit_generator.state, 'python_rng_state': random.getstate(), 'torch_rng_state': torch.get_rng_state(), 'cuda_rng_state_all': torch.cuda.get_rng_state_all(), 'topology_events': topology_events, 'residual_birth_events': residual_birth_events, 'runtime_state': runtime_state, 'input_hashes': input_hashes, 'metadata': metadata}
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
    parser = argparse.ArgumentParser(description=scene_text('TnT @SCENE_TITLE@ matched fixed-anchor/free-background ResidualBirth v8 all-@VIEW_COUNT@ run'))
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
    if not INITIAL_RESIDUAL_SEED_ENABLED or not ONLINE_RESIDUAL_BIRTHS_ENABLED:
        raise RuntimeError('ResidualBirth treatment unexpectedly disables births')
    lock = load_json(ANCHOR_LOCK)
    if lock.get('status') != 'frozen' or sha256(FOREGROUND_ANCHORS) != lock.get('foreground_sha256') or sha256(BACKGROUND_SEEDS) != lock.get('background_seed_sha256'):
        raise RuntimeError(scene_text('@SCENE_TITLE@ anchor lock mismatch'))
    foreground_arrays = load_anchor_arrays(FOREGROUND_ANCHORS)
    free_arrays, free_kind = load_free_anchor_arrays(BACKGROUND_SEEDS)
    foreground_count = len(foreground_arrays.xyz)
    if foreground_count != int(lock['foreground_count']):
        raise RuntimeError(scene_text('@SCENE_TITLE@ foreground count differs from its lock'))
    if len(free_arrays.xyz) != int(lock['background_seed_count']):
        raise RuntimeError(scene_text('@SCENE_TITLE@ background seed count differs from its lock'))
    if not np.all(free_kind == 2):
        raise RuntimeError(scene_text('@SCENE_TITLE@ free initialization must be far-field only'))
    scene_extent = float(lock['scene_extent_model_units'])
    if not np.isfinite(scene_extent) or scene_extent <= 0:
        raise RuntimeError(scene_text('invalid frozen @SCENE_TITLE@ scene extent'))
    free_center_lr_initial = FREE_CENTER_LR_INITIAL_RELATIVE * scene_extent
    free_center_lr_final = FREE_CENTER_LR_FINAL_RELATIVE * scene_extent
    scene = load_tnt_scene(PREPARED_SCENE, max_long_edge=MAX_RGB_LONG_EDGE, view_ids=FIT_IDS)
    if set(scene.views) != set(FIT_IDS):
        raise RuntimeError(scene_text('all @VIEW_COUNT@ @SCENE_TITLE@ reconstruction-fit RGB views were not loaded'))
    cameras = {view_id: to_raster_camera(scene.views[view_id], device, znear=max(1e-06, scene_extent * 0.0001), zfar=scene_extent * 8.0) for view_id in FIT_IDS}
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
    input_hashes = {'foreground_anchors': sha256(FOREGROUND_ANCHORS), 'background_free_seeds': sha256(BACKGROUND_SEEDS), 'anchor_lock': sha256(ANCHOR_LOCK)}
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
        trusted_model.eval()
        free_model.eval()
        initial_birth_rows = []
        initial_birth_candidates = 0
        with torch.no_grad():
            for index, view_id in enumerate(FIT_IDS, start=1):
                trusted_ids = trusted_visibility[view_id].to(device=device, dtype=torch.long)
                rendered = render_unified(trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, camera=cameras[view_id], trusted_ids=trusted_ids)
                target, _ = compose_target(scene.views[view_id], device, background=(0.0, 0.0, 0.0))
                births = make_residual_births(camera=cameras[view_id], rendered=rendered, target=target, anchor_xyz=trusted_model.xyz.index_select(0, trusted_ids) if len(trusted_ids) else trusted_model.xyz, source_view=view_id, sh_degree=SH_DEGREE, stride=INITIAL_BIRTH_STRIDE, max_births=INITIAL_BIRTH_MAX_PER_VIEW, alpha_threshold=INITIAL_BIRTH_ALPHA_THRESHOLD, error_threshold=INITIAL_BIRTH_ERROR_THRESHOLD, scale_pixels=INITIAL_BIRTH_SCALE_PIXELS, alpha_init=RESIDUAL_ALPHA_INIT)
                initial_birth_candidates += int(len(births['xyz']))
                initial_birth_rows.append(births)
                if index == 1 or index % 25 == 0 or index == VIEW_COUNT:
                    print(json.dumps({'stage': 'initial_residual_birth_scan', 'views_complete': index, 'views_total': VIEW_COUNT, 'candidates': initial_birth_candidates}), flush=True)
                del rendered, target, trusted_ids
        combined_initial_births = concatenate_births(initial_birth_rows, device=device, sh_degree=SH_DEGREE)
        free_before_initial_births = free_model.num_primitives
        initial_residual_birth_count = free_model.append_residual_births(free_optimizer, combined_initial_births, step=0, max_primitives=FREE_MAX_PRIMITIVES)
        if initial_residual_birth_count <= 0:
            raise RuntimeError('initial v8 residual-birth pass produced no primitives')
        print(json.dumps({'stage': 'initial_residual_births', 'candidates': initial_birth_candidates, 'appended': initial_residual_birth_count, 'before': free_before_initial_births, 'after': free_model.num_primitives}), flush=True)
        del initial_birth_rows, combined_initial_births, births
        torch.cuda.empty_cache()
        initial = evaluate_reconstruction_views(label='initial_contact', output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=CONTACT_IDS)
        write_json(output / 'metrics/initial_contact_metrics.json', initial)
        print(json.dumps({'stage': 'initial_contact', **initial['metrics']['aggregate']}), flush=True)
        topology_events = []
        residual_birth_events = []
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
        residual_birth_events = list(resume_checkpoint.get('residual_birth_events', []))
        initial_residual_birth_count = int(runtime_state.get('initial_residual_birth_count', 0))
        if initial_residual_birth_count <= 0:
            raise RuntimeError('resume checkpoint is missing initial residual births')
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
    progress = trange(start_step, TRAINING_STEPS + 1, desc=scene_text('TnT @SCENE_TITLE@ ResidualBirth v8 all@VIEW_COUNT@ 100K'))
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
        birth_event = None
        if RESIDUAL_BIRTH_FROM_STEP <= step <= RESIDUAL_BIRTH_UNTIL_STEP and step % RESIDUAL_BIRTH_INTERVAL == 0:
            births = make_residual_births(camera=cameras[view_id], rendered=rendered, target=target, anchor_xyz=trusted_model.xyz.index_select(0, trusted_ids) if len(trusted_ids) else trusted_model.xyz, source_view=view_id, sh_degree=SH_DEGREE, stride=RESIDUAL_BIRTH_STRIDE, max_births=RESIDUAL_BIRTH_MAX_PER_EVENT, alpha_threshold=RESIDUAL_BIRTH_ALPHA_THRESHOLD, error_threshold=RESIDUAL_BIRTH_ERROR_THRESHOLD, scale_pixels=RESIDUAL_BIRTH_SCALE_PIXELS, alpha_init=RESIDUAL_ALPHA_INIT)
            candidates = int(len(births['xyz']))
            before_birth = free_model.num_primitives
            appended = free_model.append_residual_births(free_optimizer, births, step=step, max_primitives=FREE_MAX_PRIMITIVES)
            birth_event = {'step': step, 'view_id': view_id, 'candidates': candidates, 'appended': appended, 'before': before_birth, 'after': free_model.num_primitives}
            residual_birth_events.append(birth_event)
            print(json.dumps({'stage': 'online_residual_birth', **birth_event}), flush=True)
            del births
        if step == TOPOLOGY_EXECUTION_GATE_STEP:
            topology_active = any((item['cloned'] + item['split'] > 0 for item in topology_events))
            online_births_active = any((item['appended'] > 0 for item in residual_birth_events))
            if not (topology_active and initial_residual_birth_count > 0 and online_births_active):
                raise RuntimeError(scene_text('@SCENE_TITLE@ treatment gate failed by step 5000: residual births and clone/split topology must both execute before spending the full 100K budget.'))
        row = {'step': step, 'view_id': view_id, 'loss': float(loss.detach()), 'l1': float(l1.detach()), 'dssim': float(dssim.detach()), 'trusted_visible': int(len(trusted_ids)), 'free_primitives': int(free_model.num_primitives), 'free_center_lr': free_center_lr, 'unified_alpha_mean': float(rendered['alpha'].mean().detach()), 'residual_birth_appended': 0 if birth_event is None else int(birth_event['appended'])}
        if step == 1 or step % 50 == 0 or event is not None or (birth_event is not None):
            if step == 1 or event is not None or birth_event is not None:
                row['free_finite_lineage'] = int((free_model.source_kind == 1).sum().item())
                row['free_far_field_lineage'] = int((free_model.source_kind == 2).sum().item())
            append_jsonl(trace, row)
        progress.set_postfix(loss=f"{row['loss']:.4f}", free=row['free_primitives'])
        del (rendered, prediction, target, l1, dssim, trusted_regularization, free_regularization, loss, trusted_ids)
        if step in set(MILESTONE_STEPS):
            metric = evaluate_reconstruction_views(label=f'contact_step_{step:06d}', output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=CONTACT_IDS)
            write_json(output / f'metrics/contact_{step:06d}.json', metric)
            print(json.dumps({'stage': 'contact_reconstruction_metrics', 'step': step, **metric['metrics']['aggregate']}), flush=True)
            if step == MATCHED_RECONSTRUCTION_STEP:
                matched = evaluate_reconstruction_views(label=f"{scene_text('all@VIEW_COUNT@_step_')}{step:06d}", output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=FIT_IDS, save_artifacts=False, diagnostic_components=False)
                write_json(output / f"{scene_text('metrics/ALL@VIEW_COUNT@_TRAINING_RECONSTRUCTION_')}{step:06d}.json", matched)
                print(json.dumps({'stage': scene_text('matched_all@VIEW_COUNT@_reconstruction_metrics'), 'step': step, **matched['metrics']['aggregate']}), flush=True)
            trusted_model.train()
            free_model.train()
            if step in set(CHECKPOINT_STEPS):
                elapsed_at_checkpoint = previous_elapsed + (time.time() - started)
                peak_at_checkpoint = max(previous_peak_vram, float(torch.cuda.max_memory_allocated() / 1024 ** 3))
                save_resume_checkpoint(LATEST_CHECKPOINT, step=step, trusted_model=trusted_model, free_model=free_model, trusted_optimizer=trusted_optimizer, free_optimizer=free_optimizer, rng=rng, topology_events=topology_events, residual_birth_events=residual_birth_events, runtime_state={'elapsed_seconds': elapsed_at_checkpoint, 'peak_cuda_memory_gib': peak_at_checkpoint, 'first_trusted_appearance_gradient': first_trusted_appearance_gradient, 'first_free_center_gradient': first_free_center_gradient, 'first_free_center_update_norm': first_free_center_update_norm, 'trusted_geometry_before': trusted_geometry_before, 'resume_count': resume_count, 'initial_residual_birth_count': initial_residual_birth_count}, input_hashes=input_hashes, metadata={'metric_scope': scene_text('all @VIEW_COUNT@ @SCENE_TITLE@ images used for fitting and evaluation'), 'heldout_nvs_claim': False, 'background_seed': 'locked matched all-view far-field archive', 'residual_births': True, 'residual_birth_rule': 'reviewed Train v8 thresholds and depth placement'})
                checkpoint_index_path = output / 'checkpoints/CHECKPOINT_INDEX.json'
                checkpoint_steps = []
                if checkpoint_index_path.is_file():
                    checkpoint_steps = list(load_json(checkpoint_index_path).get('completed_steps', []))
                if step not in checkpoint_steps:
                    checkpoint_steps.append(step)
                write_json(checkpoint_index_path, {'schema': 'gaugelock.tnt.residualbirth_checkpoint_index.v1', 'latest_step': step, 'latest_checkpoint': str(LATEST_CHECKPOINT), 'completed_steps': checkpoint_steps})
                print(json.dumps({'stage': 'atomic_resume_checkpoint', 'step': step, 'path': str(LATEST_CHECKPOINT)}), flush=True)
    elapsed = previous_elapsed + (time.time() - started)
    peak_cuda_memory_gib = max(previous_peak_vram, float(torch.cuda.max_memory_allocated() / 1024 ** 3))
    contact = load_json(output / f'metrics/contact_{TRAINING_STEPS:06d}.json')
    full = evaluate_reconstruction_views(label=scene_text('all@VIEW_COUNT@_final'), output=output, scene=scene, trusted_model=trusted_model, free_model=free_model, rasterizer=rasterizer, cameras=cameras, trusted_visibility=trusted_visibility, view_ids=FIT_IDS, save_artifacts=False, diagnostic_components=False)
    write_json(output / scene_text('metrics/ALL@VIEW_COUNT@_TRAINING_RECONSTRUCTION.json'), full)
    aggregate = full['metrics']['aggregate']
    matched_80k_path = output / f"{scene_text('metrics/ALL@VIEW_COUNT@_TRAINING_RECONSTRUCTION_')}{MATCHED_RECONSTRUCTION_STEP:06d}.json"
    if not matched_80k_path.is_file():
        raise RuntimeError(scene_text('matched 80K all-@VIEW_COUNT@ metric record is missing'))
    matched_80k = load_json(matched_80k_path)['metrics']['aggregate']
    trusted_geometry_after = tensor_fingerprint(trusted_model.xyz, trusted_model.xyz_delta)
    expected_topology_steps = list(range(DENSIFY_FROM_STEP, DENSIFY_UNTIL_STEP + 1, DENSIFY_INTERVAL))
    expected_birth_steps = list(range(RESIDUAL_BIRTH_FROM_STEP, RESIDUAL_BIRTH_UNTIL_STEP + 1, RESIDUAL_BIRTH_INTERVAL))
    checks = {scene_text('all_@VIEW_COUNT@_rgb_used_for_training'): set(scene.views) == set(FIT_IDS), scene_text('all_@VIEW_COUNT@_views_evaluated'): int(aggregate['views']) == VIEW_COUNT, 'trusted_geometry_bitwise_unchanged': trusted_geometry_after == trusted_geometry_before, 'trusted_offsets_exactly_zero': torch.count_nonzero(trusted_model.xyz_delta).item() == 0, 'trusted_appearance_trainable': bool(first_trusted_appearance_gradient and first_trusted_appearance_gradient > 0), 'free_centers_trainable': bool(first_free_center_gradient and first_free_center_gradient > 0), 'free_centers_moved': bool(first_free_center_update_norm and first_free_center_update_norm > 0), 'densification_executed': any((event['cloned'] + event['split'] > 0 for event in topology_events)), 'single_depth_sorted_rasterization': True, 'image_space_locked_over_free_compositing_absent': True, 'metric_is_training_reconstruction_not_heldout_nvs': True, 'foreground_anchor_file_preserved': sha256(FOREGROUND_ANCHORS) == anchor_sha, 'background_seed_file_preserved': sha256(BACKGROUND_SEEDS) == background_sha, 'paired_anchor_children_absent': True, 'residual_birth_population_created': bool(initial_residual_birth_count > 0 or any((item['appended'] > 0 for item in residual_birth_events))), 'far_field_seed_population_initialized': bool(np.any(free_kind == 2)), 'background_provenance_valid': bool(torch.all((free_model.source_kind == 1) | (free_model.source_kind == 2))), 'initial_residual_seeding_executed': bool(INITIAL_RESIDUAL_SEED_ENABLED and initial_residual_birth_count > 0), 'online_residual_births_executed': bool(ONLINE_RESIDUAL_BIRTHS_ENABLED and any((item['appended'] > 0 for item in residual_birth_events))), 'background_cap_matches_v8': FREE_MAX_PRIMITIVES == 2500000, 'topology_horizon_matches_v8': DENSIFY_UNTIL_STEP == 50000, 'background_population_within_cap': free_model.num_primitives <= FREE_MAX_PRIMITIVES, 'all_topology_events_within_horizon': all((DENSIFY_FROM_STEP <= int(event['step']) <= DENSIFY_UNTIL_STEP for event in topology_events)), 'topology_event_schedule_exact': [int(event['step']) for event in topology_events] == expected_topology_steps, 'all_residual_birth_events_within_horizon': all((RESIDUAL_BIRTH_FROM_STEP <= int(event['step']) <= RESIDUAL_BIRTH_UNTIL_STEP for event in residual_birth_events)), 'residual_birth_event_schedule_exact': [int(event['step']) for event in residual_birth_events] == expected_birth_steps, scene_text('matched_80k_all@VIEW_COUNT@_metric_recorded'): int(matched_80k['views']) == VIEW_COUNT, 'resumable_100k_checkpoint_recorded': LATEST_CHECKPOINT.is_file()}
    status = 'pass' if all(checks.values()) else 'fail'
    geometry_record = {'schema': 'gaugelock.tnt.residualbirth_anchor_only_geometry.v1', 'status': 'pass' if checks['trusted_geometry_bitwise_unchanged'] else 'fail', 'geometry_population': 'trusted MonoMVSNet anchors only', 'render_populations': ['trusted anchors', 'free far-field and finite residual-born background'], 'free_background_excluded': True, 'trusted_count': trusted_model.num_anchors, 'free_count_excluded': free_model.num_primitives, 'trusted_centers_bitwise_unchanged': checks['trusted_geometry_bitwise_unchanged']}
    geometry_ply = output / scene_text('geometry/@SCENE_TITLE@_trusted_anchors_fixed.ply')
    export_anchor_ply(geometry_ply, foreground_arrays)
    geometry_record['mesh_lab_point_cloud'] = str(geometry_ply)
    write_json(output / 'ANCHOR_ONLY_GEOMETRY.json', geometry_record)
    result = {'schema': EXPERIMENT_SCHEMA, 'status': status, 'training_steps': TRAINING_STEPS, 'warm_start_pretraining_steps': 0, 'metric_name': 'training-view reconstruction PSNR/SSIM', 'metric_scope': scene_text('all @VIEW_COUNT@ @SCENE_TITLE@ images used for fitting and evaluation'), 'heldout_nvs_claim': False, 'comparison_note': scene_text('Evaluation scope matches the all-image @SCENE_TITLE@ reconstruction category; this is not held-out novel-view synthesis.'), 'method': {'control_identity': scene_text('matched @SCENE_TITLE@ ResidualBirth treatment; only the reviewed v8 residual-birth operation differs from NoBirth'), 'paired_anchor_children': None, 'residual_birth_population': 'high-error/low-alpha pixels unprojected with the Train v8 depth-placement rule into the shared free population', 'background_initialization': scene_text('the exact locked all-view far-field seed archive used by the matched @SCENE_TITLE@ NoBirth control'), 'renderer': 'one native depth-sorted 2DGS rasterization', 'trusted_geometry': 'immutable MonoMVSNet centers (rho=0)', 'trusted_trainable': ['SH3 appearance', 'opacity', 'scale', 'in-plane rotation'], 'unsupported_region': 'fully free 2DGS centers and topology', 'free_parameters': ['center', 'anisotropic_scale', 'rotation', 'opacity', 'SH3 appearance'], 'topology': ['residual birth', 'clone', 'split', 'prune'], 'residual_birth_schedule': {'initial_stride': INITIAL_BIRTH_STRIDE, 'initial_max_per_view': INITIAL_BIRTH_MAX_PER_VIEW, 'from_step': RESIDUAL_BIRTH_FROM_STEP, 'until_step': RESIDUAL_BIRTH_UNTIL_STEP, 'interval': RESIDUAL_BIRTH_INTERVAL, 'max_per_event': RESIDUAL_BIRTH_MAX_PER_EVENT, 'online_stride': RESIDUAL_BIRTH_STRIDE}, 'topology_schedule': {'from_step': DENSIFY_FROM_STEP, 'until_step': DENSIFY_UNTIL_STEP, 'interval': DENSIFY_INTERVAL, 'gradient_quantile': DENSIFY_GRAD_QUANTILE, 'gradient_floor': DENSIFY_GRAD_FLOOR, 'max_new_per_event': DENSIFY_MAX_NEW_PER_EVENT, 'prune_from_step': PRUNE_FROM_STEP, 'prune_opacity': PRUNE_OPACITY_THRESHOLD}, 'image_space_compositing': None}, 'populations': {'trusted_count': foreground_count, 'free_seed_count': len(free_arrays.xyz), 'free_warm_start_count': 0, 'initial_residual_birth_count': initial_residual_birth_count, 'online_residual_birth_count': sum((int(event['appended']) for event in residual_birth_events)), 'free_final_count': free_model.num_primitives, 'free_capacity': FREE_MAX_PRIMITIVES, 'free_final_finite_lineage_count': int((free_model.source_kind == 1).sum().item()), 'free_final_far_field_lineage_count': int((free_model.source_kind == 2).sum().item()), 'finite_seed_count': int((free_kind == 1).sum()), 'far_field_seed_count': int((free_kind == 2).sum())}, 'warm_start': None, 'trusted_geometry_fingerprint_before': trusted_geometry_before, 'trusted_geometry_fingerprint_after': trusted_geometry_after, 'initial_contact_metrics': initial['metrics']['aggregate'], 'final_contact_metrics': contact['metrics']['aggregate'], scene_text('all@VIEW_COUNT@_training_reconstruction'): aggregate, scene_text('all@VIEW_COUNT@_training_reconstruction_80k'): matched_80k, 'checks': checks, 'topology_events': topology_events, 'residual_birth_events': residual_birth_events, 'elapsed_seconds': elapsed, 'peak_cuda_memory_gib': peak_cuda_memory_gib, 'resumed': resume_count > 0, 'resume_count': resume_count, 'trusted_visibility': visibility_record, 'first_trusted_appearance_gradient_norm': first_trusted_appearance_gradient, 'first_free_center_gradient_norm': first_free_center_gradient, 'first_free_center_update_norm': first_free_center_update_norm, 'outputs': {'checkpoint': str(LATEST_CHECKPOINT), 'checkpoint_index': str(output / 'checkpoints/CHECKPOINT_INDEX.json'), 'anchor_only_geometry': str(output / 'ANCHOR_ONLY_GEOMETRY.json'), 'mesh_lab_point_cloud': str(geometry_ply), 'per_view_metrics': str(output / scene_text('metrics/ALL@VIEW_COUNT@_TRAINING_RECONSTRUCTION.json')), 'matched_80k_per_view_metrics': str(matched_80k_path), 'contact_sheet': contact['contact_sheet']}}
    write_json(output / 'RUN_RESULT.json', result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"{scene_text('GAUGELOCK TnT @SCENE_UPPER@ RESIDUALBIRTH V8 ALL@VIEW_COUNT@ 100K: ')}{status.upper()}")
if __name__ == '__main__':
    main()
