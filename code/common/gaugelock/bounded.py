from __future__ import annotations

import math
from pathlib import Path

import torch

from .movable import MovableAnchorControl


class BoundedAnchorControl(MovableAnchorControl):
    """Trainable-center K=1 control with a hard L2 displacement budget.

    The original MonoMVSNet anchors stay immutable in ``self.xyz``. We optimize
    an auxiliary ``xyz_delta`` tensor and project every anchor back into an
    L2-ball of radius ``radius_mm`` after each optimizer step:

        Δx_i <- Π_{||·||_2 <= ρ}(Δx_i)

    where ρ is measured in DTU world units (millimetres).
    """

    def __init__(self, *args, radius_mm: float = math.inf, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.radius_mm = float(radius_mm)
        if self.radius_mm < 0:
            raise ValueError("radius_mm must be non-negative or inf")

    @torch.no_grad()
    def project_center_offsets(self) -> None:
        if math.isinf(self.radius_mm):
            return
        if self.radius_mm == 0.0:
            self.xyz_delta.zero_()
            return
        norms = torch.linalg.norm(self.xyz_delta, dim=-1, keepdim=True)
        scale = torch.clamp(self.radius_mm / norms.clamp_min(1e-12), max=1.0)
        self.xyz_delta.mul_(scale)

    @torch.no_grad()
    def max_constraint_violation_mm(self) -> float:
        if math.isinf(self.radius_mm):
            return 0.0
        norms = torch.linalg.norm(self.xyz_delta, dim=-1)
        return float(torch.clamp(norms - self.radius_mm, min=0).max().cpu())

    @torch.no_grad()
    def radius_saturation_fraction(self, atol: float = 1e-5) -> float:
        if math.isinf(self.radius_mm):
            return 0.0
        norms = torch.linalg.norm(self.xyz_delta, dim=-1)
        return float((norms >= (self.radius_mm - atol)).float().mean().cpu())
