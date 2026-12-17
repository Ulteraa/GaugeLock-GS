from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .movable import MovableAnchorControl


def project_l2_per_anchor(delta: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    """Return exact row-wise projection onto ||delta_i||_2 <= radius_i."""
    if delta.ndim != 2 or delta.shape[-1] != 3:
        raise ValueError(f"delta must have shape [N,3], got {tuple(delta.shape)}")
    if radius.ndim != 1 or radius.shape[0] != delta.shape[0]:
        raise ValueError(f"radius must have shape [N], got {tuple(radius.shape)}")
    if not torch.isfinite(radius).all() or torch.any(radius < 0):
        raise ValueError("radius vector must be finite and non-negative")
    norms = torch.linalg.norm(delta, dim=-1, keepdim=True)
    scale = torch.clamp(radius[:, None] / norms.clamp_min(1e-12), max=1.0)
    return delta * scale


class AdaptiveBoundedAnchorControl(MovableAnchorControl):
    """GaugeLock with an immutable hard radius rho_i for every MVS anchor."""

    def __init__(
        self,
        *args: Any,
        radius_per_anchor_mm: np.ndarray | torch.Tensor,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if isinstance(radius_per_anchor_mm, torch.Tensor):
            rho = radius_per_anchor_mm.detach().to(device=self.xyz.device, dtype=torch.float32)
        else:
            rho = torch.from_numpy(np.asarray(radius_per_anchor_mm, dtype=np.float32)).to(self.xyz.device)
        rho = rho.reshape(-1).contiguous()
        if rho.shape != (self.num_anchors,):
            raise ValueError(f"radius vector shape {tuple(rho.shape)} != ({self.num_anchors},)")
        if not torch.isfinite(rho).all() or torch.any(rho < 0):
            raise ValueError("radius vector must be finite and non-negative")
        self.register_buffer("radius_per_anchor_mm", rho, persistent=True)

    @torch.no_grad()
    def project_center_offsets(self) -> None:
        self.xyz_delta.copy_(project_l2_per_anchor(self.xyz_delta, self.radius_per_anchor_mm))

    @torch.no_grad()
    def max_constraint_violation_mm(self) -> float:
        norms = torch.linalg.norm(self.xyz_delta, dim=-1)
        return float(torch.clamp(norms - self.radius_per_anchor_mm, min=0).max().cpu())

    @torch.no_grad()
    def radius_saturation_fraction(self, atol: float = 1e-5) -> float:
        norms = torch.linalg.norm(self.xyz_delta, dim=-1)
        return float((norms >= (self.radius_per_anchor_mm - atol)).float().mean().cpu())

    @torch.no_grad()
    def budget_summary(self) -> dict:
        rho = self.radius_per_anchor_mm.detach().cpu().double()
        q = torch.quantile(rho, torch.tensor([0.01,0.05,0.10,0.25,0.5,0.75,0.90,0.95,0.99], dtype=torch.float64))
        return {
            "min": float(rho.min()), "p01": float(q[0]), "p05": float(q[1]),
            "p10": float(q[2]), "p25": float(q[3]), "median": float(q[4]),
            "mean": float(rho.mean()), "p75": float(q[5]), "p90": float(q[6]),
            "p95": float(q[7]), "p99": float(q[8]), "max": float(rho.max()),
        }

    @torch.no_grad()
    def budget_utilization_summary(self) -> dict:
        mag = torch.linalg.norm(self.xyz_delta.detach().float(), dim=-1)
        rho = self.radius_per_anchor_mm.detach().float().clamp_min(1e-12)
        u = (mag / rho).clamp_min(0)
        x = u.cpu().double()
        q = torch.quantile(x, torch.tensor([0.5,0.9,0.95,0.99], dtype=torch.float64))
        return {
            "mean": float(x.mean()),
            "median": float(q[0]), "p90": float(q[1]),
            "p95": float(q[2]), "p99": float(q[3]), "max": float(x.max()),
            "fraction_ge_0p90": float((x >= .90).double().mean()),
            "fraction_ge_0p99": float((x >= .99).double().mean()),
        }
