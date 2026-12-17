# Consolidated from GaugeLock_TnT_Ignatius_ResidualBirth100K_v8/GaugeLock_TnT_Ignatius_ResidualBirth100K_v8/residual_births.py
from __future__ import annotations
from protocol import scene_text
import math
import torch
from torch import nn
from gaugelock.model import wxyz_to_rotation_matrix
PARAMETER_NAMES = ('xyz', 'log_scales', 'rotation_raw', 'opacity_logit', 'sh_coeffs')

def _logit(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(1e-06, 1.0 - 1e-06)
    return torch.log(value) - torch.log1p(-value)

def _empty_birth(device: torch.device, sh_degree: int) -> dict[str, torch.Tensor]:
    return {'xyz': torch.empty((0, 3), device=device), 'log_scales': torch.empty((0, 2), device=device), 'rotation_raw': torch.empty((0, 4), device=device), 'opacity_logit': torch.empty((0, 1), device=device), 'sh_coeffs': torch.empty((0, (int(sh_degree) + 1) ** 2, 3), device=device), 'source_view': torch.empty((0,), dtype=torch.int32, device=device), 'birth_score': torch.empty((0,), device=device)}

def quaternion_from_z_axis(normal: torch.Tensor) -> torch.Tensor:
    """Return wxyz quaternions mapping local +z to each unit normal."""
    normal = torch.nn.functional.normalize(normal, dim=-1)
    z = torch.zeros_like(normal)
    z[:, 2] = 1.0
    cross = torch.cross(z, normal, dim=-1)
    dot = (z * normal).sum(dim=-1, keepdim=True)
    q = torch.cat((1.0 + dot, cross), dim=-1)
    opposite = dot[:, 0] < -0.9999
    if bool(opposite.any()):
        q[opposite] = q.new_tensor((0.0, 1.0, 0.0, 0.0))
    return torch.nn.functional.normalize(q, dim=-1)

@torch.no_grad()
def make_residual_births(*, camera, rendered: dict[str, torch.Tensor], target: torch.Tensor, anchor_xyz: torch.Tensor, source_view: int, sh_degree: int, stride: int, max_births: int, alpha_threshold: float, error_threshold: float, scale_pixels: float, alpha_init: float) -> dict[str, torch.Tensor]:
    """Unproject high-error, low-coverage pixels into a free 2DGS population.

    Valid rendered depths are reused. Truly uncovered pixels are distributed
    deterministically over four robust scene-depth layers, which is the key
    difference from cloning an already projected MVS child.
    """
    device = target.device
    if stride < 1 or max_births < 0:
        raise ValueError('invalid residual-birth sampling budget')
    if not 0 < alpha_init < 1 or scale_pixels <= 0:
        raise ValueError('invalid residual-birth initialization')
    if max_births == 0:
        return _empty_birth(device, sh_degree)
    prediction = rendered['rgb'].detach().clamp(0, 1)
    alpha = rendered['alpha'].detach()[0].clamp(0, 1)
    depth = rendered['depth_median'].detach()[0]
    if tuple(prediction.shape) != tuple(target.shape) or tuple(alpha.shape) != tuple(target.shape[1:]):
        raise RuntimeError('residual-birth image shape mismatch')
    height, width = (int(target.shape[1]), int(target.shape[2]))
    ys = torch.arange(stride // 2, height, stride, device=device, dtype=torch.long)
    xs = torch.arange(stride // 2, width, stride, device=device, dtype=torch.long)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    flat_y, flat_x = (grid_y.reshape(-1), grid_x.reshape(-1))
    residual = (prediction - target).abs().mean(dim=0)
    grid_error = residual[flat_y, flat_x]
    grid_alpha = alpha[flat_y, flat_x]
    eligible = (grid_error >= float(error_threshold)) & (grid_alpha <= float(alpha_threshold))
    candidate = torch.nonzero(eligible, as_tuple=False).flatten()
    if not len(candidate):
        return _empty_birth(device, sh_degree)
    score_all = grid_error + 0.35 * (1.0 - grid_alpha)
    if len(candidate) > int(max_births):
        selected_order = torch.topk(score_all.index_select(0, candidate), int(max_births), sorted=False).indices
        candidate = candidate.index_select(0, selected_order)
    x = flat_x.index_select(0, candidate)
    y = flat_y.index_select(0, candidate)
    score = score_all.index_select(0, candidate)
    cam = anchor_xyz @ camera.R.T + camera.t
    visible_z = cam[:, 2]
    visible_z = visible_z[torch.isfinite(visible_z) & (visible_z > max(float(camera.znear) * 2.0, 0.0001)) & (visible_z < float(camera.zfar) * 0.95)]
    if not len(visible_z):
        raise RuntimeError('cannot derive residual-birth depth layers')
    depth_layers = torch.quantile(visible_z.float(), torch.tensor((0.3, 0.55, 0.82, 0.95), device=device))
    depth_layers[-1] = torch.minimum(depth_layers[-1] * 1.15, depth_layers.new_tensor(float(camera.zfar) * 0.9))
    layer_id = (torch.div(x, stride, rounding_mode='floor') + 3 * torch.div(y, stride, rounding_mode='floor') + int(source_view)) % len(depth_layers)
    selected_depth = depth_layers.index_select(0, layer_id.long())
    rendered_depth = depth[y, x]
    use_rendered_depth = torch.isfinite(rendered_depth) & (rendered_depth > float(camera.znear) * 2.0) & (rendered_depth < float(camera.zfar) * 0.95) & (alpha[y, x] > 0.15)
    selected_depth = torch.where(use_rendered_depth, rendered_depth, selected_depth).clamp(float(camera.znear) * 2.0, float(camera.zfar) * 0.9)
    pixel = torch.stack((x.float(), y.float(), torch.ones_like(x, dtype=torch.float32)), dim=0)
    camera_xyz = torch.linalg.inv(camera.K.float()) @ pixel * selected_depth[None]
    world_xyz = torch.linalg.solve(camera.R.float(), camera_xyz - camera.t.float()[:, None]).T.contiguous()
    toward_camera = camera.camera_center.float()[None] - world_xyz
    rotation = quaternion_from_z_axis(toward_camera)
    fx = camera.K[0, 0].float().clamp_min(1e-06)
    fy = camera.K[1, 1].float().clamp_min(1e-06)
    scale = torch.stack((selected_depth * float(scale_pixels) / fx, selected_depth * float(scale_pixels) / fy), dim=-1).clamp_min(1e-06)
    color = target[:, y, x].T.clamp(0, 1)
    sh = target.new_zeros((len(x), (int(sh_degree) + 1) ** 2, 3))
    sh[:, 0] = (color - 0.5) / 0.28209479177387814
    opacity = target.new_full((len(x), 1), float(alpha_init))
    result = {'xyz': world_xyz, 'log_scales': torch.log(scale), 'rotation_raw': rotation, 'opacity_logit': _logit(opacity), 'sh_coeffs': sh, 'source_view': torch.full((len(x),), int(source_view), device=device, dtype=torch.int32), 'birth_score': score}
    for value in result.values():
        if torch.is_floating_point(value) and (not bool(torch.isfinite(value).all())):
            raise RuntimeError('non-finite residual birth')
    return result

def concatenate_births(rows: list[dict[str, torch.Tensor]], *, device: torch.device, sh_degree: int) -> dict[str, torch.Tensor]:
    nonempty = [row for row in rows if len(row['xyz'])]
    if not nonempty:
        return _empty_birth(device, sh_degree)
    keys = (*PARAMETER_NAMES, 'source_view', 'birth_score')
    return {key: torch.cat([row[key] for row in nonempty], dim=0) for key in keys}

class ResidualFree2DGS(nn.Module):
    """Independent render-only 2DGS primitives born from image residuals."""

    def __init__(self, births: dict[str, torch.Tensor], *, sh_degree: int) -> None:
        super().__init__()
        n = int(len(births['xyz']))
        if n == 0:
            raise ValueError('initial residual population cannot be empty')
        self.sh_degree = int(sh_degree)
        for name in PARAMETER_NAMES:
            setattr(self, name, nn.Parameter(births[name].detach().contiguous()))
        self.register_buffer('source_view', births['source_view'].detach().to(torch.int32).contiguous())
        self.register_buffer('generation', torch.zeros(n, dtype=torch.uint8, device=self.xyz.device))
        self.register_buffer('birth_step', torch.zeros(n, dtype=torch.int32, device=self.xyz.device))
        self.register_buffer('grad_accum', torch.zeros(n, device=self.xyz.device), persistent=False)
        self.register_buffer('grad_denom', torch.zeros(n, device=self.xyz.device), persistent=False)
        self.register_buffer('max_radii', torch.zeros(n, device=self.xyz.device), persistent=False)
        center = torch.median(self.xyz.detach(), dim=0).values
        radius = torch.linalg.norm(self.xyz.detach() - center[None], dim=-1)
        self.scene_extent = float(torch.quantile(radius, 0.95).clamp_min(0.0001).cpu())

    @property
    def num_primitives(self) -> int:
        return int(len(self.xyz))

    def optimizer(self, *, color_lr: float, opacity_lr: float, scale_lr: float, rotation_lr: float, center_lr: float) -> torch.optim.Adam:
        groups = [{'params': [self.sh_coeffs], 'lr': color_lr, 'name': 'appearance'}, {'params': [self.opacity_logit], 'lr': opacity_lr, 'name': 'opacity'}, {'params': [self.log_scales], 'lr': scale_lr, 'name': 'scale'}, {'params': [self.rotation_raw], 'lr': rotation_lr, 'name': 'rotation'}, {'params': [self.xyz], 'lr': center_lr, 'name': 'center'}]
        return torch.optim.Adam(groups, lr=0.0, eps=1e-15, foreach=False)

    def component_tensors(self, ids: torch.Tensor | None=None) -> dict[str, torch.Tensor]:
        values = {}
        for name in PARAMETER_NAMES:
            value = getattr(self, name)
            values[name] = value if ids is None else value.index_select(0, ids.long())
        result = {'means3D': values['xyz'].contiguous(), 'scales': torch.exp(values['log_scales'].clamp(-12.0, 5.0)).contiguous(), 'rotations': torch.nn.functional.normalize(values['rotation_raw'], dim=-1).contiguous(), 'opacities': torch.sigmoid(values['opacity_logit']).clamp(1e-06, 1 - 1e-06).contiguous(), 'shs': values['sh_coeffs'].contiguous(), 'sh_degree': self.sh_degree}
        if torch.is_grad_enabled() and (not result['means3D'].requires_grad):
            raise RuntimeError('residual centers lost their gradient path')
        return result

    def regularization(self) -> torch.Tensor:
        return self.log_scales.sum() * 0.0

    def update_center_lr(self, optimizer: torch.optim.Optimizer, *, step: int, total_steps: int, initial: float, final: float) -> float:
        fraction = min(max(float(step) / max(int(total_steps), 1), 0.0), 1.0)
        lr = math.exp(math.log(float(initial)) * (1 - fraction) + math.log(float(final)) * fraction)
        for group in optimizer.param_groups:
            if group.get('name') == 'center':
                group['lr'] = lr
                break
        return lr

    @torch.no_grad()
    def record_densification_stats(self, means2d_gradient: torch.Tensor | None, radii: torch.Tensor) -> None:
        if means2d_gradient is None:
            raise RuntimeError('residual rasterizer did not retain screen-space gradients')
        if len(radii) != self.num_primitives or len(means2d_gradient) != self.num_primitives:
            raise RuntimeError('residual densification-stat shape mismatch')
        visible = radii > 0
        gradient = torch.linalg.norm(means2d_gradient[:, :2], dim=-1)
        self.grad_accum[visible] += gradient[visible]
        self.grad_denom[visible] += 1
        self.max_radii[visible] = torch.maximum(self.max_radii[visible], radii[visible])

    def _replace_topology(self, optimizer: torch.optim.Optimizer, tensors: dict[str, torch.Tensor], *, old_indices: torch.Tensor, appended_count: int, source_view: torch.Tensor, generation: torch.Tensor, birth_step: torch.Tensor) -> None:
        old_count = self.num_primitives
        old_indices = old_indices.to(device=self.xyz.device, dtype=torch.long)
        groups = {str(group.get('name')): group for group in optimizer.param_groups}
        group_for = {'xyz': 'center', 'log_scales': 'scale', 'rotation_raw': 'rotation', 'opacity_logit': 'opacity', 'sh_coeffs': 'appearance'}
        for name in PARAMETER_NAMES:
            old_parameter = getattr(self, name)
            new_parameter = nn.Parameter(tensors[name].detach().contiguous())
            group = groups[group_for[name]]
            if len(group['params']) != 1 or group['params'][0] is not old_parameter:
                raise RuntimeError(f'residual optimizer group drift: {name}')
            old_state = optimizer.state.pop(old_parameter, {})
            new_state = {}
            for key, value in old_state.items():
                if torch.is_tensor(value) and value.ndim > 0 and (value.shape[0] == old_count):
                    kept = value.index_select(0, old_indices)
                    zeros = value.new_zeros((appended_count, *value.shape[1:]))
                    new_state[key] = torch.cat((kept, zeros), dim=0)
                else:
                    new_state[key] = value
            group['params'][0] = new_parameter
            if new_state:
                optimizer.state[new_parameter] = new_state
            setattr(self, name, new_parameter)
        self.source_view = source_view.detach().to(torch.int32).contiguous()
        self.generation = generation.detach().to(torch.uint8).contiguous()
        self.birth_step = birth_step.detach().to(torch.int32).contiguous()
        n = self.num_primitives
        self.grad_accum = torch.zeros(n, device=self.xyz.device)
        self.grad_denom = torch.zeros(n, device=self.xyz.device)
        self.max_radii = torch.zeros(n, device=self.xyz.device)

    @torch.no_grad()
    def append_births(self, optimizer: torch.optim.Optimizer, births: dict[str, torch.Tensor], *, step: int, max_primitives: int) -> int:
        available = max(0, int(max_primitives) - self.num_primitives)
        count = min(int(len(births['xyz'])), available)
        if count == 0:
            return 0
        appended = {name: births[name][:count] for name in PARAMETER_NAMES}
        old_ids = torch.arange(self.num_primitives, device=self.xyz.device)
        tensors = {name: torch.cat((getattr(self, name), appended[name]), dim=0) for name in PARAMETER_NAMES}
        source_view = torch.cat((self.source_view, births['source_view'][:count]), dim=0)
        generation = torch.cat((self.generation, torch.zeros(count, dtype=torch.uint8, device=self.xyz.device)), dim=0)
        birth_step = torch.cat((self.birth_step, torch.full((count,), int(step), dtype=torch.int32, device=self.xyz.device)), dim=0)
        self._replace_topology(optimizer, tensors, old_indices=old_ids, appended_count=count, source_view=source_view, generation=generation, birth_step=birth_step)
        return count

    @torch.no_grad()
    def densify_and_prune(self, optimizer: torch.optim.Optimizer, *, current_step: int, grad_floor: float, grad_quantile: float, max_new: int, max_primitives: int, prune_opacity: float, percent_dense: float, allow_prune: bool, prune_grace_steps: int=500) -> dict:
        n = self.num_primitives
        score = self.grad_accum / self.grad_denom.clamp_min(1.0)
        observed = self.grad_denom > 0
        if not 0 <= float(grad_quantile) <= 1:
            raise ValueError('grad_quantile must be in [0,1]')
        adaptive = float(torch.quantile(score[observed], float(grad_quantile)).cpu()) if bool(observed.any()) else float(grad_floor)
        threshold = max(float(grad_floor), adaptive)
        alpha = torch.sigmoid(self.opacity_logit[:, 0])
        old_enough = int(current_step) - self.birth_step >= int(prune_grace_steps)
        prune = torch.zeros(n, dtype=torch.bool, device=self.xyz.device)
        if allow_prune:
            prune = (alpha < float(prune_opacity)) & observed & old_enough
        survivor_count = int((~prune).sum())
        budget = min(int(max_new), max(0, int(max_primitives) - survivor_count))
        candidates = (score >= threshold) & (alpha >= max(float(prune_opacity), 0.0001)) & ~prune & observed
        candidate_ids = torch.nonzero(candidates, as_tuple=False).flatten()
        if len(candidate_ids) > budget:
            order = torch.topk(score.index_select(0, candidate_ids), budget).indices
            candidate_ids = candidate_ids.index_select(0, order)
        if budget == 0:
            candidate_ids = candidate_ids[:0]
        scales = torch.exp(self.log_scales).max(dim=-1).values
        split_threshold = float(percent_dense) * self.scene_extent
        split_ids = candidate_ids[scales.index_select(0, candidate_ids) > split_threshold]
        clone_ids = candidate_ids[scales.index_select(0, candidate_ids) <= split_threshold]
        keep = (~prune).clone()
        keep[split_ids] = False
        keep_ids = torch.nonzero(keep, as_tuple=False).flatten()
        clone = {name: getattr(self, name).index_select(0, clone_ids) for name in PARAMETER_NAMES}
        clone_source = self.source_view.index_select(0, clone_ids)
        clone_generation = (self.generation.index_select(0, clone_ids).to(torch.int16) + 1).clamp_max(255).to(torch.uint8)
        clone_birth = torch.full((len(clone_ids),), int(current_step), dtype=torch.int32, device=self.xyz.device)
        if len(split_ids):
            split_xyz = self.xyz.index_select(0, split_ids)
            split_scale = torch.exp(self.log_scales.index_select(0, split_ids))
            split_rotation = torch.nn.functional.normalize(self.rotation_raw.index_select(0, split_ids), dim=-1)
            frame = wxyz_to_rotation_matrix(split_rotation)
            tangent_std = torch.cat((split_scale, torch.zeros((len(split_ids), 1), device=self.xyz.device)), dim=-1)
            samples = torch.randn((2, len(split_ids), 3), device=self.xyz.device, dtype=self.xyz.dtype) * tangent_std[None]
            offsets = torch.einsum('nij,knj->kni', frame, samples)
            split_children = {'xyz': (split_xyz[None] + offsets).reshape(-1, 3), 'log_scales': self.log_scales.index_select(0, split_ids)[None].expand(2, -1, -1).reshape(-1, 2) - math.log(1.6), 'rotation_raw': split_rotation[None].expand(2, -1, -1).reshape(-1, 4), 'opacity_logit': self.opacity_logit.index_select(0, split_ids)[None].expand(2, -1, -1).reshape(-1, 1), 'sh_coeffs': self.sh_coeffs.index_select(0, split_ids)[None].expand(2, -1, -1, -1).reshape(-1, (self.sh_degree + 1) ** 2, 3)}
            split_source = self.source_view.index_select(0, split_ids)[None].expand(2, -1).reshape(-1)
            next_generation = (self.generation.index_select(0, split_ids).to(torch.int16) + 1).clamp_max(255).to(torch.uint8)
            split_generation = next_generation[None].expand(2, -1).reshape(-1)
            split_birth = torch.full((2 * len(split_ids),), int(current_step), dtype=torch.int32, device=self.xyz.device)
        else:
            split_children = {name: getattr(self, name)[:0] for name in PARAMETER_NAMES}
            split_source = self.source_view[:0]
            split_generation = self.generation[:0]
            split_birth = self.birth_step[:0]
        appended = {name: torch.cat((clone[name], split_children[name]), dim=0) for name in PARAMETER_NAMES}
        tensors = {name: torch.cat((getattr(self, name).index_select(0, keep_ids), appended[name]), dim=0) for name in PARAMETER_NAMES}
        source_view = torch.cat((self.source_view.index_select(0, keep_ids), clone_source, split_source), dim=0)
        generation = torch.cat((self.generation.index_select(0, keep_ids), clone_generation, split_generation), dim=0)
        birth_step = torch.cat((self.birth_step.index_select(0, keep_ids), clone_birth, split_birth), dim=0)
        appended_count = int(len(clone_ids) + 2 * len(split_ids))
        self._replace_topology(optimizer, tensors, old_indices=keep_ids, appended_count=appended_count, source_view=source_view, generation=generation, birth_step=birth_step)
        return {'before': n, 'after': self.num_primitives, 'cloned': int(len(clone_ids)), 'split': int(len(split_ids)), 'pruned': int(prune.sum()), 'candidates': int(candidates.sum()), 'observed': int(observed.sum()), 'gradient_mean': float(score[observed].mean().cpu()) if bool(observed.any()) else 0.0, 'gradient_quantile': float(grad_quantile), 'gradient_threshold': threshold, 'split_threshold': split_threshold}
