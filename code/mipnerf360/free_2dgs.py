from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gaugelock.model import AnchorArrays, wxyz_to_rotation_matrix


PARAMETER_NAMES = (
    "xyz",
    "log_scales",
    "rotation_raw",
    "opacity_logit",
    "sh_coeffs",
)


def _logit(alpha: torch.Tensor) -> torch.Tensor:
    alpha = alpha.clamp(1e-6, 1.0 - 1e-6)
    return torch.log(alpha) - torch.log1p(-alpha)


class Free2DGS(nn.Module):
    """A dynamic 2D Gaussian population with standard topology freedom.

    Unlike GaugeLock anchors, every center is an actual Parameter.  The class
    supports Adam-state-preserving pruning and append operations so that
    gradient-driven clone/split events do not silently restart optimization.
    """

    def __init__(
        self,
        arrays: AnchorArrays,
        base_scale: torch.Tensor,
        base_quaternion: torch.Tensor,
        *,
        source_kind: np.ndarray,
        sh_degree: int = 3,
        device: str | torch.device = "cuda",
    ) -> None:
        super().__init__()
        if sh_degree not in (0, 1, 2, 3):
            raise ValueError("sh_degree must be in {0,1,2,3}")
        device = torch.device(device)
        n = len(arrays.xyz)
        if n == 0:
            raise ValueError("free population cannot be empty")
        if len(base_scale) != n or tuple(base_quaternion.shape) != (n, 4):
            raise ValueError("free initialization geometry shape mismatch")
        source_kind_tensor = torch.as_tensor(source_kind, dtype=torch.uint8, device=device)
        if tuple(source_kind_tensor.shape) != (n,) or not bool(
            torch.all((source_kind_tensor == 1) | (source_kind_tensor == 2))
        ):
            raise ValueError("free seeds must be finite-depth or far-field")

        xyz = torch.as_tensor(arrays.xyz, dtype=torch.float32, device=device)
        rgb = torch.as_tensor(
            arrays.rgb.astype(np.float32) / 255.0,
            dtype=torch.float32,
            device=device,
        )
        scale_multiplier = torch.where(
            source_kind_tensor == 1,
            torch.full((n,), 1.25, device=device),
            torch.full((n,), 1.75, device=device),
        )
        scale = (
            base_scale.to(device=device, dtype=torch.float32).reshape(-1)
            * scale_multiplier
        ).clamp_min(1e-6)
        scales = torch.stack((scale, scale), dim=-1)
        rotation = torch.nn.functional.normalize(
            base_quaternion.to(device=device, dtype=torch.float32), dim=-1
        )
        initial_alpha = torch.where(
            source_kind_tensor == 1,
            torch.full((n,), 0.10, device=device),
            torch.full((n,), 0.20, device=device),
        )
        sh_dim = (sh_degree + 1) ** 2
        sh = torch.zeros((n, sh_dim, 3), dtype=torch.float32, device=device)
        c0 = 0.28209479177387814
        sh[:, 0] = (rgb - 0.5) / c0

        self.sh_degree = int(sh_degree)
        self.xyz = nn.Parameter(xyz.contiguous())
        self.log_scales = nn.Parameter(torch.log(scales).contiguous())
        self.rotation_raw = nn.Parameter(rotation.contiguous())
        self.opacity_logit = nn.Parameter(_logit(initial_alpha)[:, None].contiguous())
        self.sh_coeffs = nn.Parameter(sh.contiguous())
        self.register_buffer("source_kind", source_kind_tensor.contiguous(), persistent=True)
        self.register_buffer(
            "generation", torch.zeros(n, dtype=torch.uint8, device=device), persistent=True
        )
        self.register_buffer(
            "topology_step", torch.zeros(n, dtype=torch.int32, device=device), persistent=True
        )
        self.register_buffer("grad_accum", torch.zeros(n, device=device), persistent=False)
        self.register_buffer("grad_denom", torch.zeros(n, device=device), persistent=False)
        self.register_buffer("max_radii", torch.zeros(n, device=device), persistent=False)
        self.register_buffer(
            "scale_reference_log",
            torch.median(torch.log(scales)).detach(),
            persistent=True,
        )
        center = torch.median(xyz, dim=0).values
        radius = torch.linalg.norm(xyz - center[None], dim=-1)
        self.scene_extent = float(torch.quantile(radius, 0.95).clamp_min(1e-4).cpu())

    @property
    def num_primitives(self) -> int:
        return int(self.xyz.shape[0])

    def optimizer(
        self,
        *,
        color_lr: float,
        opacity_lr: float,
        scale_lr: float,
        rotation_lr: float,
        center_lr: float,
    ) -> torch.optim.Adam:
        groups = [
            {"params": [self.sh_coeffs], "lr": color_lr, "name": "appearance"},
            {"params": [self.opacity_logit], "lr": opacity_lr, "name": "opacity"},
            {"params": [self.log_scales], "lr": scale_lr, "name": "scale"},
            {"params": [self.rotation_raw], "lr": rotation_lr, "name": "rotation"},
            {"params": [self.xyz], "lr": center_lr, "name": "center"},
        ]
        return torch.optim.Adam(groups, lr=0.0, eps=1e-15, foreach=False)

    def update_center_lr(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        step: int,
        total_steps: int,
        initial: float,
        final: float,
    ) -> float:
        if initial <= 0 or final <= 0 or total_steps <= 0:
            raise ValueError("invalid center learning-rate schedule")
        progress = min(max(float(step) / float(total_steps), 0.0), 1.0)
        value = math.exp(
            math.log(float(initial)) * (1.0 - progress)
            + math.log(float(final)) * progress
        )
        groups = [group for group in optimizer.param_groups if group.get("name") == "center"]
        if len(groups) != 1:
            raise RuntimeError("free center optimizer group is not unique")
        groups[0]["lr"] = value
        return value

    def component_tensors(self, ids: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if ids is None:
            xyz = self.xyz
            scales = self.log_scales
            rotations = self.rotation_raw
            opacity = self.opacity_logit
            shs = self.sh_coeffs
        else:
            ids = ids.to(device=self.xyz.device, dtype=torch.long)
            xyz = self.xyz.index_select(0, ids)
            scales = self.log_scales.index_select(0, ids)
            rotations = self.rotation_raw.index_select(0, ids)
            opacity = self.opacity_logit.index_select(0, ids)
            shs = self.sh_coeffs.index_select(0, ids)
        result = {
            "means3D": xyz.contiguous(),
            "scales": torch.exp(scales.clamp(-12.0, 5.0)).contiguous(),
            "rotations": torch.nn.functional.normalize(rotations, dim=-1).contiguous(),
            "opacities": torch.sigmoid(opacity).clamp(1e-6, 1 - 1e-6).contiguous(),
            "shs": shs.contiguous(),
            "sh_degree": self.sh_degree,
        }
        if torch.is_grad_enabled() and not result["means3D"].requires_grad:
            raise RuntimeError("free 2DGS centers lost their gradient path")
        return result

    def regularization(self) -> torch.Tensor:
        # Match v8: the render-only background has unrestricted scale freedom.
        return self.log_scales.sum() * 0.0

    @torch.no_grad()
    def record_densification_stats(
        self, means2d_gradient: torch.Tensor | None, radii: torch.Tensor
    ) -> None:
        if means2d_gradient is None:
            raise RuntimeError("free rasterizer did not retain screen-space gradients")
        if len(radii) != self.num_primitives or len(means2d_gradient) != self.num_primitives:
            raise RuntimeError("free densification-stat shape mismatch")
        visible = radii > 0
        gradient = torch.linalg.norm(means2d_gradient[:, :2], dim=-1)
        self.grad_accum[visible] += gradient[visible]
        self.grad_denom[visible] += 1
        self.max_radii[visible] = torch.maximum(self.max_radii[visible], radii[visible])

    def _replace_topology(
        self,
        optimizer: torch.optim.Optimizer,
        tensors: dict[str, torch.Tensor],
        *,
        old_indices: torch.Tensor,
        appended_count: int,
        source_kind: torch.Tensor,
        generation: torch.Tensor,
        topology_step: torch.Tensor,
    ) -> None:
        old_count = self.num_primitives
        if old_indices.dtype != torch.long:
            old_indices = old_indices.long()
        if int(old_indices.max()) >= old_count if len(old_indices) else False:
            raise RuntimeError("topology mapping references an invalid old primitive")
        groups = {str(group.get("name")): group for group in optimizer.param_groups}
        for name in PARAMETER_NAMES:
            old_parameter = getattr(self, name)
            new_value = tensors[name].detach().contiguous()
            new_parameter = nn.Parameter(new_value, requires_grad=True)
            group_name = {
                "xyz": "center",
                "log_scales": "scale",
                "rotation_raw": "rotation",
                "opacity_logit": "opacity",
                "sh_coeffs": "appearance",
            }[name]
            group = groups[group_name]
            if len(group["params"]) != 1 or group["params"][0] is not old_parameter:
                raise RuntimeError(f"optimizer group drift for {name}")
            old_state = optimizer.state.pop(old_parameter, {})
            new_state = {}
            for key, value in old_state.items():
                if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == old_count:
                    kept = value.index_select(0, old_indices)
                    zeros = value.new_zeros((appended_count, *value.shape[1:]))
                    new_state[key] = torch.cat((kept, zeros), dim=0)
                else:
                    new_state[key] = value
            group["params"][0] = new_parameter
            if new_state:
                optimizer.state[new_parameter] = new_state
            setattr(self, name, new_parameter)
        self.source_kind = source_kind.detach().to(
            device=self.xyz.device, dtype=torch.uint8
        ).contiguous()
        self.generation = generation.detach().to(
            device=self.xyz.device, dtype=torch.uint8
        ).contiguous()
        self.topology_step = topology_step.detach().to(
            device=self.xyz.device, dtype=torch.int32
        ).contiguous()
        n = self.num_primitives
        self.grad_accum = torch.zeros(n, device=self.xyz.device)
        self.grad_denom = torch.zeros(n, device=self.xyz.device)
        self.max_radii = torch.zeros(n, device=self.xyz.device)

    @torch.no_grad()
    def densify_and_prune(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        current_step: int,
        grad_floor: float,
        grad_quantile: float,
        max_new: int,
        max_primitives: int,
        prune_opacity: float,
        percent_dense: float,
        allow_prune: bool,
        prune_grace_steps: int = 500,
    ) -> dict:
        n = self.num_primitives
        score = self.grad_accum / self.grad_denom.clamp_min(1.0)
        observed = self.grad_denom > 0
        if not 0 <= float(grad_quantile) <= 1:
            raise ValueError("grad_quantile must be in [0,1]")
        adaptive = (
            float(torch.quantile(score[observed], float(grad_quantile)).cpu())
            if bool(observed.any())
            else float(grad_floor)
        )
        threshold = max(float(grad_floor), adaptive)
        alpha = torch.sigmoid(self.opacity_logit[:, 0])
        old_enough = (
            int(current_step) - self.topology_step
        ) >= int(prune_grace_steps)
        prune = torch.zeros(n, dtype=torch.bool, device=self.xyz.device)
        if allow_prune:
            prune = (
                (alpha < float(prune_opacity)) & observed & old_enough
            )
        available = max(0, int(max_primitives) - int((~prune).sum()))
        budget = min(int(max_new), available)
        candidates = (
            (score >= threshold)
            & (alpha >= max(float(prune_opacity), 1e-4))
            & (~prune)
            & observed
        )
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
        # Match the official 2DGS/3DGS topology semantics: clone small
        # high-gradient primitives in place; replace every large
        # high-gradient primitive by two tangent-plane samples whose scale is
        # divided by 0.8 * 2.
        keep = (~prune).clone()
        keep[split_ids] = False
        keep_ids = torch.nonzero(keep, as_tuple=False).flatten()

        clone = {
            name: getattr(self, name).index_select(0, clone_ids)
            for name in PARAMETER_NAMES
        }
        clone_kinds = self.source_kind.index_select(0, clone_ids)
        clone_generation = (
            self.generation.index_select(0, clone_ids).to(torch.int16) + 1
        ).clamp_max(255).to(torch.uint8)
        clone_steps = torch.full(
            (len(clone_ids),),
            int(current_step),
            dtype=torch.int32,
            device=self.xyz.device,
        )
        if len(split_ids):
            split_xyz = self.xyz.index_select(0, split_ids)
            split_scale = torch.exp(self.log_scales.index_select(0, split_ids))
            split_rotation = torch.nn.functional.normalize(
                self.rotation_raw.index_select(0, split_ids), dim=-1
            )
            frame = wxyz_to_rotation_matrix(split_rotation)
            tangent_std = torch.cat(
                (
                    split_scale,
                    torch.zeros((len(split_ids), 1), device=self.xyz.device),
                ),
                dim=-1,
            )
            samples = torch.randn(
                (2, len(split_ids), 3),
                device=self.xyz.device,
                dtype=self.xyz.dtype,
            ) * tangent_std[None]
            offsets = torch.einsum("nij,knj->kni", frame, samples)
            split_children = {
                "xyz": (split_xyz[None] + offsets).reshape(-1, 3),
                "log_scales": (
                    self.log_scales.index_select(0, split_ids)[None]
                    .expand(2, -1, -1)
                    .reshape(-1, 2)
                    - math.log(1.6)
                ),
                "rotation_raw": split_rotation[None].expand(2, -1, -1).reshape(-1, 4),
                "opacity_logit": self.opacity_logit.index_select(0, split_ids)[None]
                .expand(2, -1, -1)
                .reshape(-1, 1),
                "sh_coeffs": self.sh_coeffs.index_select(0, split_ids)[None]
                .expand(2, -1, -1, -1)
                .reshape(-1, (self.sh_degree + 1) ** 2, 3),
            }
            split_kinds = self.source_kind.index_select(0, split_ids)[None]
            split_kinds = split_kinds.expand(2, -1).reshape(-1)
            next_generation = (
                self.generation.index_select(0, split_ids).to(torch.int16) + 1
            ).clamp_max(255).to(torch.uint8)
            split_generation = next_generation[None].expand(2, -1).reshape(-1)
            split_steps = torch.full(
                (2 * len(split_ids),),
                int(current_step),
                dtype=torch.int32,
                device=self.xyz.device,
            )
        else:
            split_children = {
                name: getattr(self, name)[:0] for name in PARAMETER_NAMES
            }
            split_kinds = self.source_kind[:0]
            split_generation = self.generation[:0]
            split_steps = self.topology_step[:0]
        appended = {
            name: torch.cat((clone[name], split_children[name]), dim=0)
            for name in PARAMETER_NAMES
        }
        appended_kinds = torch.cat((clone_kinds, split_kinds), dim=0)
        appended_generation = torch.cat(
            (clone_generation, split_generation), dim=0
        )
        appended_steps = torch.cat((clone_steps, split_steps), dim=0)

        tensors = {
            name: torch.cat((getattr(self, name).index_select(0, keep_ids), appended[name]), dim=0)
            for name in PARAMETER_NAMES
        }
        kinds = torch.cat((self.source_kind.index_select(0, keep_ids), appended_kinds), dim=0)
        generation = torch.cat(
            (self.generation.index_select(0, keep_ids), appended_generation), dim=0
        )
        topology_step = torch.cat(
            (self.topology_step.index_select(0, keep_ids), appended_steps), dim=0
        )
        appended_count = int(len(appended_kinds))
        self._replace_topology(
            optimizer,
            tensors,
            old_indices=keep_ids,
            appended_count=appended_count,
            source_kind=kinds,
            generation=generation,
            topology_step=topology_step,
        )
        return {
            "before": n,
            "after": self.num_primitives,
            "cloned": int(len(clone_ids)),
            "split": int(len(split_ids)),
            "pruned": int(prune.sum()),
            "candidates": int(candidates.sum()),
            "observed": int(observed.sum()),
            "gradient_mean": float(score[observed].mean().cpu())
            if bool(observed.any())
            else 0.0,
            "gradient_quantile": float(grad_quantile),
            "gradient_threshold": threshold,
            "split_threshold": split_threshold,
        }

    def save_checkpoint(self, path: str | Path, *, step: int, metadata: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "schema": "gaugelock.unified_hybrid.free_2dgs.v5",
                "step": int(step),
                "sh_degree": self.sh_degree,
                "num_primitives": self.num_primitives,
                "model": {
                    name: getattr(self, name).detach().cpu()
                    for name in PARAMETER_NAMES
                },
                "source_kind": self.source_kind.detach().cpu(),
                "generation": self.generation.detach().cpu(),
                "topology_step": self.topology_step.detach().cpu(),
                "metadata": metadata,
            },
            path,
        )
