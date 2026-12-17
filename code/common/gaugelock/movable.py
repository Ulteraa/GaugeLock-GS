from __future__ import annotations

from pathlib import Path

import torch

from .model import FrozenAnchorMixture, quaternion_multiply


class MovableAnchorControl(FrozenAnchorMixture):
    """K=1 control with a trainable offset for every MVS anchor.

    The original MonoMVSNet anchor tensor remains a persistent immutable buffer.
    Rendering uses ``xyz + xyz_delta``.  This makes the control reversible and
    allows exact measurement of photometrically induced geometric drift.
    """

    def __init__(self, *args, **kwargs) -> None:
        components = int(kwargs.get("components", 1))
        if components != 1:
            raise ValueError("Center-freedom control is defined for K=1 only")
        super().__init__(*args, **kwargs)
        self.xyz_delta = torch.nn.Parameter(torch.zeros_like(self.xyz))

    def component_tensors(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if ids.dtype != torch.long:
            ids = ids.long()
        xyz = self.xyz.index_select(0, ids) + self.xyz_delta.index_select(0, ids)
        base_scale = self.base_scale.index_select(0, ids)
        base_q = self.base_quaternion.index_select(0, ids)
        delta = self.log_scale_delta.index_select(0, ids).clamp(-1.5, 1.5)
        angle = self.angle.index_select(0, ids)
        shs = self.sh_coeffs.index_select(0, ids)
        total_alpha = torch.sigmoid(
            self.total_opacity_logit.index_select(0, ids)
        ).clamp(1e-6, 1 - 1e-6)
        weights = self.mixture_weights(ids)

        beta_total = -torch.log1p(-total_alpha)
        alpha = -torch.expm1(-(beta_total * weights))
        scales = base_scale[:, None, None] * torch.exp(delta)
        half = 0.5 * angle
        local_q = torch.stack(
            [
                torch.cos(half),
                torch.zeros_like(half),
                torch.zeros_like(half),
                torch.sin(half),
            ],
            dim=-1,
        )
        rotations = quaternion_multiply(base_q[:, None, :], local_q)
        rotations = torch.nn.functional.normalize(rotations, dim=-1)

        result = {
            "means3D": xyz[:, None, :].reshape(-1, 3).contiguous(),
            "scales": scales.reshape(-1, 2).contiguous(),
            "rotations": rotations.reshape(-1, 4).contiguous(),
            "opacities": alpha.reshape(-1, 1).contiguous(),
            "shs": shs.reshape(-1, (self.sh_degree + 1) ** 2, 3).contiguous(),
            "sh_degree": self.sh_degree,
            "anchor_ids": ids,
            "mixture_weights": weights,
            "total_alpha": total_alpha,
        }
        # Evaluation intentionally runs under ``torch.no_grad()``.  In that
        # context the derived means tensor must be detached, even though
        # ``xyz_delta`` remains a trainable Parameter.  Require a gradient path
        # only while autograd is enabled (i.e. in the actual training step).
        if torch.is_grad_enabled() and not result["means3D"].requires_grad:
            raise RuntimeError(
                "Movable means3D unexpectedly have no gradient path while autograd is enabled"
            )
        return result

    def optimizer(
        self,
        *,
        color_lr: float = 0.01,
        opacity_lr: float = 0.01,
        scale_lr: float = 0.002,
        angle_lr: float = 0.002,
        mix_lr: float = 0.005,
        center_lr: float = 8e-4,
    ) -> torch.optim.Optimizer:
        del mix_lr
        groups = [
            {"params": [self.sh_coeffs], "lr": color_lr, "name": "appearance"},
            {"params": [self.total_opacity_logit], "lr": opacity_lr, "name": "opacity"},
            {"params": [self.log_scale_delta], "lr": scale_lr, "name": "scale"},
            {"params": [self.angle], "lr": angle_lr, "name": "angle"},
            {"params": [self.xyz_delta], "lr": center_lr, "name": "center"},
        ]
        return torch.optim.Adam(groups, lr=0.0, eps=1e-15, foreach=False)

    def load_frozen_k1_checkpoint(self, path: str | Path) -> dict:
        ckpt = super().load_same_k_checkpoint(path)
        with torch.no_grad():
            self.xyz_delta.zero_()
        return ckpt

    def save_center_checkpoint(self, path: str | Path, *, step: int, metadata: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "schema": "gaugelock.movable_anchor_control.v2",
            "step": int(step),
            "components": 1,
            "sh_degree": self.sh_degree,
            "num_anchors": self.num_anchors,
            "model": {
                "log_scale_delta": self.log_scale_delta.detach().cpu(),
                "angle": self.angle.detach().cpu(),
                "total_opacity_logit": self.total_opacity_logit.detach().cpu(),
                "mix_logits": self.mix_logits.detach().cpu(),
                "sh_coeffs": self.sh_coeffs.detach().cpu(),
                "xyz_delta": self.xyz_delta.detach().cpu(),
            },
            "metadata": metadata,
        }
        torch.save(state, path)

    @torch.no_grad()
    def displacement_summary(self) -> dict:
        d = self.xyz_delta.detach().float()
        n = torch.nn.functional.normalize(self.normal.detach().float(), dim=-1)
        magnitude = torch.linalg.norm(d, dim=-1)
        normal_signed = (d * n).sum(dim=-1)
        normal_abs = normal_signed.abs()
        tangent = torch.linalg.norm(d - normal_signed[:, None] * n, dim=-1)
        local_scale = self.base_scale.detach().float().clamp_min(1e-8)
        relative = magnitude / local_scale

        def stats(x: torch.Tensor) -> dict:
            x = x.detach().cpu().double()
            q = torch.quantile(
                x,
                torch.tensor([0.5, 0.9, 0.95, 0.99], dtype=torch.float64),
            )
            return {
                "mean": float(x.mean()),
                "rms": float(torch.sqrt(torch.mean(x.square()))),
                "median": float(q[0]),
                "p90": float(q[1]),
                "p95": float(q[2]),
                "p99": float(q[3]),
                "max": float(x.max()),
            }

        return {
            "euclidean_mm": stats(magnitude),
            "normal_abs_mm": stats(normal_abs),
            "tangent_mm": stats(tangent),
            "signed_normal_mm": {
                **stats(normal_signed.abs()),
                "signed_mean": float(normal_signed.double().mean().cpu()),
            },
            "relative_to_local_spacing": stats(relative),
            "fraction_gt_0_05mm": float((magnitude > 0.05).float().mean()),
            "fraction_gt_0_10mm": float((magnitude > 0.10).float().mean()),
            "fraction_gt_0_25mm": float((magnitude > 0.25).float().mean()),
            "fraction_gt_0_50mm": float((magnitude > 0.50).float().mean()),
            "fraction_gt_1_00mm": float((magnitude > 1.00).float().mean()),
            "fraction_gt_0_25_spacing": float((relative > 0.25).float().mean()),
            "fraction_gt_0_50_spacing": float((relative > 0.50).float().mean()),
            "fraction_gt_1_00_spacing": float((relative > 1.00).float().mean()),
        }
