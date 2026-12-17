from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .utils import inverse_sigmoid


def _require_finite(name: str, x: torch.Tensor) -> None:
    if not torch.isfinite(x).all():
        raise RuntimeError(f"{name} contains non-finite values")


def rotation_matrix_to_wxyz(R: torch.Tensor) -> torch.Tensor:
    if R.ndim != 3 or R.shape[-2:] != (3, 3):
        raise ValueError("R must have shape (N,3,3)")
    _require_finite("rotation matrix", R)
    q = torch.empty((len(R), 4), dtype=R.dtype, device=R.device)
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]

    m0 = trace > 0
    if m0.any():
        s = torch.sqrt((trace[m0] + 1.0).clamp_min(1e-12)) * 2.0
        q[m0, 0] = 0.25 * s
        q[m0, 1] = (R[m0, 2, 1] - R[m0, 1, 2]) / s
        q[m0, 2] = (R[m0, 0, 2] - R[m0, 2, 0]) / s
        q[m0, 3] = (R[m0, 1, 0] - R[m0, 0, 1]) / s

    m1 = (~m0) & (R[:, 0, 0] >= R[:, 1, 1]) & (R[:, 0, 0] >= R[:, 2, 2])
    if m1.any():
        s = torch.sqrt((1.0 + R[m1, 0, 0] - R[m1, 1, 1] - R[m1, 2, 2]).clamp_min(1e-12)) * 2.0
        q[m1, 0] = (R[m1, 2, 1] - R[m1, 1, 2]) / s
        q[m1, 1] = 0.25 * s
        q[m1, 2] = (R[m1, 0, 1] + R[m1, 1, 0]) / s
        q[m1, 3] = (R[m1, 0, 2] + R[m1, 2, 0]) / s

    m2 = (~m0) & (~m1) & (R[:, 1, 1] >= R[:, 2, 2])
    if m2.any():
        s = torch.sqrt((1.0 + R[m2, 1, 1] - R[m2, 0, 0] - R[m2, 2, 2]).clamp_min(1e-12)) * 2.0
        q[m2, 0] = (R[m2, 0, 2] - R[m2, 2, 0]) / s
        q[m2, 1] = (R[m2, 0, 1] + R[m2, 1, 0]) / s
        q[m2, 2] = 0.25 * s
        q[m2, 3] = (R[m2, 1, 2] + R[m2, 2, 1]) / s

    m3 = ~(m0 | m1 | m2)
    if m3.any():
        s = torch.sqrt((1.0 + R[m3, 2, 2] - R[m3, 0, 0] - R[m3, 1, 1]).clamp_min(1e-12)) * 2.0
        q[m3, 0] = (R[m3, 1, 0] - R[m3, 0, 1]) / s
        q[m3, 1] = (R[m3, 0, 2] + R[m3, 2, 0]) / s
        q[m3, 2] = (R[m3, 1, 2] + R[m3, 2, 1]) / s
        q[m3, 3] = 0.25 * s

    q = torch.nn.functional.normalize(q, dim=-1)
    q = torch.where(q[:, :1] < 0, -q, q)
    return q.contiguous()


def wxyz_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.empty((len(q), 3, 3), dtype=q.dtype, device=q.device)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def quaternion_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def frames_from_normals(normals: torch.Tensor) -> torch.Tensor:
    """Create proper rotation matrices whose third column is the normal."""
    n = torch.nn.functional.normalize(normals, dim=-1)
    z = torch.tensor([0.0, 0.0, 1.0], dtype=n.dtype, device=n.device).expand_as(n)
    y = torch.tensor([0.0, 1.0, 0.0], dtype=n.dtype, device=n.device).expand_as(n)
    helper = torch.where((n[:, 2:3].abs() < 0.9), z, y)
    t1 = torch.nn.functional.normalize(torch.cross(helper, n, dim=-1), dim=-1)
    t2 = torch.cross(n, t1, dim=-1)
    R = torch.stack([t1, t2, n], dim=-1)
    det = torch.linalg.det(R)
    if torch.max(torch.abs(det - 1.0)) > 1e-4:
        raise RuntimeError("Failed to construct right-handed tangent frames")
    return R


def base_quaternions_from_normals(normals: torch.Tensor, chunk: int = 500_000) -> torch.Tensor:
    out = []
    for start in range(0, len(normals), chunk):
        R = frames_from_normals(normals[start:start + chunk])
        out.append(rotation_matrix_to_wxyz(R))
    return torch.cat(out, dim=0).contiguous()


@dataclass
class AnchorArrays:
    xyz: np.ndarray
    rgb: np.ndarray
    normal: np.ndarray
    confidence: np.ndarray
    support: np.ndarray


def load_anchor_arrays(path: str | Path) -> AnchorArrays:
    z = np.load(path)
    required = {"xyz", "rgb", "normal", "confidence", "support", "frozen"}
    missing = sorted(required - set(z.files))
    if missing:
        raise RuntimeError(f"Anchor file missing arrays: {missing}")
    if not bool(z["frozen"]):
        raise RuntimeError("Anchor archive is not marked frozen")
    xyz = np.asarray(z["xyz"], dtype=np.float32)
    rgb = np.asarray(z["rgb"], dtype=np.uint8)
    normal = np.asarray(z["normal"], dtype=np.float32)
    confidence = np.asarray(z["confidence"], dtype=np.float32)
    support = np.asarray(z["support"], dtype=np.int32)
    n = len(xyz)
    if xyz.shape != (n, 3) or rgb.shape != (n, 3) or normal.shape != (n, 3):
        raise RuntimeError("Invalid anchor array shapes")
    if confidence.shape != (n,) or support.shape != (n,):
        raise RuntimeError("Invalid anchor metadata shapes")
    if not np.isfinite(xyz).all() or not np.isfinite(normal).all():
        raise RuntimeError("Non-finite anchor geometry")
    return AnchorArrays(xyz, rgb, normal, confidence, support)


class FrozenAnchorMixture(nn.Module):
    """K co-located tangent surfels at every immutable anchor.

    The registered ``xyz`` and ``normal`` buffers never require gradients.
    Trainable freedom is restricted to tangential scale, in-plane angle,
    optical occupancy, mixture allocation, and spherical-harmonic appearance.
    """

    def __init__(self, arrays: AnchorArrays, base_scale: torch.Tensor,
                 components: int = 1, alpha_init: float = 0.03,
                 scale_multiplier: float = 1.0, sh_degree: int = 1,
                 base_quaternion: torch.Tensor | None = None,
                 device: str | torch.device = "cuda") -> None:
        super().__init__()
        if components not in (1, 2):
            raise ValueError("Pilot supports K=1 or K=2")
        self.components = int(components)
        if sh_degree not in (0, 1, 2, 3):
            raise ValueError("sh_degree must be in {0,1,2,3}")
        self.sh_degree = int(sh_degree)
        device = torch.device(device)
        xyz = torch.from_numpy(arrays.xyz).to(device=device)
        normals = torch.from_numpy(arrays.normal).to(device=device)
        normals = torch.nn.functional.normalize(normals, dim=-1)
        rgb = torch.from_numpy(arrays.rgb.astype(np.float32) / 255.0).to(device=device)
        confidence = torch.from_numpy(arrays.confidence).to(device=device)
        support = torch.from_numpy(arrays.support.astype(np.float32)).to(device=device)
        base_scale = base_scale.to(device=device, dtype=torch.float32).reshape(-1)
        if len(base_scale) != len(xyz):
            raise ValueError("base_scale length mismatch")
        base_scale = (base_scale * float(scale_multiplier)).clamp_min(1e-5)

        self.register_buffer("xyz", xyz.contiguous(), persistent=True)
        self.register_buffer("normal", normals.contiguous(), persistent=True)
        self.register_buffer("base_scale", base_scale.contiguous(), persistent=True)
        self.register_buffer("confidence", confidence.contiguous(), persistent=True)
        self.register_buffer("support", support.contiguous(), persistent=True)
        if base_quaternion is None:
            base_q = base_quaternions_from_normals(normals)
        else:
            base_q = base_quaternion.to(device=device, dtype=torch.float32)
            if base_q.shape != (len(xyz), 4):
                raise ValueError("base_quaternion shape mismatch")
            base_q = torch.nn.functional.normalize(base_q, dim=-1)
        self.register_buffer("base_quaternion", base_q.contiguous(), persistent=True)

        K = self.components
        log_scale_delta = torch.zeros((len(xyz), K, 2), device=device)
        angles = torch.zeros((len(xyz), K), device=device)
        sh_dim = (self.sh_degree + 1) ** 2
        sh_coeffs = torch.zeros((len(xyz), K, sh_dim, 3), dtype=torch.float32, device=device)
        # Standard 3DGS/2DGS DC initialization: RGB = C0 * SH_0 + 0.5.
        c0 = 0.28209479177387814
        sh_coeffs[:, :, 0, :] = ((rgb - 0.5) / c0)[:, None, :]
        if K == 2:
            # Deterministic symmetry breaking while retaining co-located centers.
            log_scale_delta[:, 0, 0] = 0.06
            log_scale_delta[:, 0, 1] = -0.06
            log_scale_delta[:, 1, 0] = -0.06
            log_scale_delta[:, 1, 1] = 0.06
            angles[:, 1] = math.pi / 2.0
            eps = 0.01 * torch.tanh(normals[:, 0:1]) / 0.28209479177387814
            sh_coeffs[:, 0, 0, :] += eps
            sh_coeffs[:, 1, 0, :] -= eps

        self.log_scale_delta = nn.Parameter(log_scale_delta)
        self.angle = nn.Parameter(angles)
        self.total_opacity_logit = nn.Parameter(
            torch.full((len(xyz), 1), float(inverse_sigmoid(torch.tensor(alpha_init))), device=device)
        )
        self.mix_logits = nn.Parameter(torch.zeros((len(xyz), K), device=device))
        self.sh_coeffs = nn.Parameter(sh_coeffs)

        for name in ("xyz", "normal", "base_scale", "base_quaternion"):
            if getattr(self, name).requires_grad:
                raise RuntimeError(f"Frozen geometry buffer {name} unexpectedly requires gradients")

    @property
    def num_anchors(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def num_primitives(self) -> int:
        return self.num_anchors * self.components

    def mixture_weights(self, ids: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.mix_logits if ids is None else self.mix_logits.index_select(0, ids)
        if self.components == 1:
            return torch.ones_like(logits)
        return torch.softmax(logits, dim=-1)

    def component_tensors(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        if ids.dtype != torch.long:
            ids = ids.long()
        Kc = self.components
        xyz = self.xyz.index_select(0, ids)
        base_scale = self.base_scale.index_select(0, ids)
        base_q = self.base_quaternion.index_select(0, ids)
        delta = self.log_scale_delta.index_select(0, ids).clamp(-1.5, 1.5)
        angle = self.angle.index_select(0, ids)
        shs = self.sh_coeffs.index_select(0, ids)
        total_alpha = torch.sigmoid(self.total_opacity_logit.index_select(0, ids)).clamp(1e-6, 1 - 1e-6)
        weights = self.mixture_weights(ids)

        beta_total = -torch.log1p(-total_alpha)
        beta_component = beta_total * weights
        alpha = -torch.expm1(-beta_component)

        scales = base_scale[:, None, None] * torch.exp(delta)
        half = 0.5 * angle
        local_q = torch.stack([
            torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)
        ], dim=-1)
        rotations = quaternion_multiply(base_q[:, None, :].expand(-1, Kc, -1), local_q)
        rotations = torch.nn.functional.normalize(rotations, dim=-1)

        means = xyz[:, None, :].expand(-1, Kc, -1)
        result = {
            "means3D": means.reshape(-1, 3).contiguous(),
            "scales": scales.reshape(-1, 2).contiguous(),
            "rotations": rotations.reshape(-1, 4).contiguous(),
            "opacities": alpha.reshape(-1, 1).contiguous(),
            "shs": shs.reshape(-1, (self.sh_degree + 1) ** 2, 3).contiguous(),
            "sh_degree": self.sh_degree,
            "anchor_ids": ids,
            "mixture_weights": weights,
            "total_alpha": total_alpha,
        }
        if result["means3D"].requires_grad:
            raise RuntimeError("Frozen means3D unexpectedly require gradients")
        return result

    def regularization(self, ids: torch.Tensor, entropy_weight: float,
                       scale_weight: float, angle_weight: float) -> dict[str, torch.Tensor]:
        delta = self.log_scale_delta.index_select(0, ids)
        angle = self.angle.index_select(0, ids)
        weights = self.mixture_weights(ids)
        entropy = -(weights * torch.log(weights.clamp_min(1e-8))).sum(dim=-1).mean()
        scale = delta.square().mean()
        # In-plane angle is periodic; this weak term only prevents numerical drift.
        angle_reg = torch.sin(angle).square().mean()
        total = entropy_weight * entropy + scale_weight * scale + angle_weight * angle_reg
        return {"total": total, "entropy": entropy, "scale": scale, "angle": angle_reg}

    def optimizer(self, *, color_lr: float = 0.01, opacity_lr: float = 0.01,
                  scale_lr: float = 0.002, angle_lr: float = 0.002,
                  mix_lr: float = 0.005) -> torch.optim.Optimizer:
        groups = [
            {"params": [self.sh_coeffs], "lr": color_lr, "name": "appearance"},
            {"params": [self.total_opacity_logit], "lr": opacity_lr, "name": "opacity"},
            {"params": [self.log_scale_delta], "lr": scale_lr, "name": "scale"},
            {"params": [self.angle], "lr": angle_lr, "name": "angle"},
        ]
        if self.components > 1:
            groups.append({"params": [self.mix_logits], "lr": mix_lr, "name": "mix"})
        return torch.optim.Adam(groups, lr=0.0, eps=1e-15, foreach=False)

    def save_checkpoint(self, path: str | Path, *, step: int, metadata: dict) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "schema": "gaugelock.frozen_anchor_mixture.v1",
            "step": int(step),
            "components": self.components,
            "sh_degree": self.sh_degree,
            "num_anchors": self.num_anchors,
            "model": {
                "log_scale_delta": self.log_scale_delta.detach().cpu(),
                "angle": self.angle.detach().cpu(),
                "total_opacity_logit": self.total_opacity_logit.detach().cpu(),
                "mix_logits": self.mix_logits.detach().cpu(),
                "sh_coeffs": self.sh_coeffs.detach().cpu(),
            },
            "metadata": metadata,
        }
        torch.save(state, path)

    def load_same_k_checkpoint(self, path: str | Path) -> dict:
        """Load a checkpoint into an identical K representation.

        This is used for the equal-budget continuation control. The optimizer
        is intentionally reinitialized, matching the fresh optimizer used by
        the K=2 warm start. Frozen geometry buffers are never loaded or changed.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if int(ckpt.get("components", -1)) != self.components:
            raise RuntimeError(
                f"Same-K warm-start component mismatch: checkpoint K={ckpt.get('components')} "
                f"model K={self.components}"
            )
        if int(ckpt.get("num_anchors", -1)) != self.num_anchors:
            raise RuntimeError("Same-K warm-start anchor count mismatch")
        if int(ckpt.get("sh_degree", -1)) != self.sh_degree:
            raise RuntimeError("Same-K warm-start SH degree mismatch")
        src = ckpt.get("model")
        if not isinstance(src, dict):
            raise RuntimeError("Malformed Same-K checkpoint: missing model state")
        expected = {
            "log_scale_delta": self.log_scale_delta,
            "angle": self.angle,
            "total_opacity_logit": self.total_opacity_logit,
            "mix_logits": self.mix_logits,
            "sh_coeffs": self.sh_coeffs,
        }
        with torch.no_grad():
            for name, dst in expected.items():
                if name not in src:
                    raise RuntimeError(f"Malformed Same-K checkpoint: missing {name}")
                value = src[name]
                if tuple(value.shape) != tuple(dst.shape):
                    raise RuntimeError(
                        f"Same-K warm-start shape mismatch for {name}: "
                        f"{tuple(value.shape)} != {tuple(dst.shape)}"
                    )
                dst.copy_(value.to(device=dst.device, dtype=dst.dtype))
        return ckpt

    def load_k1_checkpoint_into_k2(self, path: str | Path) -> dict:
        if self.components != 2:
            raise RuntimeError("K=1 warm start is only valid for a K=2 model")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if int(ckpt.get("components", -1)) != 1:
            raise RuntimeError("Warm-start checkpoint is not K=1")
        if int(ckpt.get("num_anchors", -1)) != self.num_anchors:
            raise RuntimeError("Warm-start anchor count mismatch")
        if int(ckpt.get("sh_degree", -1)) != self.sh_degree:
            raise RuntimeError("Warm-start SH degree mismatch")
        src = ckpt["model"]
        with torch.no_grad():
            base_delta = src["log_scale_delta"].to(self.log_scale_delta.device)
            base_angle = src["angle"].to(self.angle.device)
            base_opacity = src["total_opacity_logit"].to(self.total_opacity_logit.device)
            base_sh = src["sh_coeffs"].to(self.sh_coeffs.device)
            self.total_opacity_logit.copy_(base_opacity)
            self.log_scale_delta[:, 0].copy_(base_delta[:, 0] + torch.tensor([0.04, -0.04], device=self.log_scale_delta.device))
            self.log_scale_delta[:, 1].copy_(base_delta[:, 0] + torch.tensor([-0.04, 0.04], device=self.log_scale_delta.device))
            self.angle[:, 0].copy_(base_angle[:, 0])
            self.angle[:, 1].copy_(base_angle[:, 0] + math.pi / 2.0)
            self.sh_coeffs[:, 0].copy_(base_sh[:, 0])
            self.sh_coeffs[:, 1].copy_(base_sh[:, 0])
            eps = 0.005 * torch.tanh(self.normal[:, 0:1]) / 0.28209479177387814
            self.sh_coeffs[:, 0, 0, :].add_(eps)
            self.sh_coeffs[:, 1, 0, :].sub_(eps)
            self.mix_logits.zero_()
        return ckpt
