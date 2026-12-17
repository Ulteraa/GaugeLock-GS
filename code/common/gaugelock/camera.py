from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from .data import View


@dataclass(frozen=True)
class RasterCamera:
    H: int
    W: int
    tanfovx: float
    tanfovy: float
    world_view_transform: torch.Tensor
    full_proj_transform: torch.Tensor
    camera_center: torch.Tensor
    K: torch.Tensor
    R: torch.Tensor
    t: torch.Tensor
    znear: float
    zfar: float


def projection_matrix_from_intrinsics(
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    W: int,
    H: int,
    znear: float,
    zfar: float,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if not (fx > 0 and fy > 0 and W > 0 and H > 0 and zfar > znear > 0):
        raise ValueError("Invalid camera parameters")
    P = torch.zeros((4, 4), dtype=dtype, device=device)
    P[0, 0] = 2.0 * fx / float(W)
    P[1, 1] = 2.0 * fy / float(H)
    P[0, 2] = 2.0 * (cx - 0.5 * W) / float(W)
    P[1, 2] = 2.0 * (cy - 0.5 * H) / float(H)
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def to_raster_camera(view: View, device: torch.device,
                     znear: float = 0.1, zfar: float = 5000.0) -> RasterCamera:
    K = view.K.to(device=device)
    R = view.R.to(device=device)
    t = view.t.to(device=device)
    H, W = int(view.H), int(view.W)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    fovx = 2.0 * math.atan(W / (2.0 * fx))
    fovy = 2.0 * math.atan(H / (2.0 * fy))

    w2c = torch.eye(4, dtype=K.dtype, device=device)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    world_view = w2c.T.contiguous()
    projection = projection_matrix_from_intrinsics(
        fx, fy, cx, cy, W, H, znear, zfar,
        dtype=K.dtype, device=device,
    ).T.contiguous()
    full_proj = world_view.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
    # The native 2DGS convention stores the transposed world-to-camera
    # matrix and reads the camera centre from its inverse.  Do not validate
    # this against ``-R.T @ t``: DTU camera text files contain rounded
    # rotations, so R is close to, but not exactly, orthonormal.  For a
    # general invertible world-to-camera block the exact centre solves
    #
    #     R C + t = 0.
    #
    # Computing in float64 avoids amplifying the text-rounding error when
    # translations are hundreds of DTU units.
    world_view64 = world_view.to(dtype=torch.float64)
    center64 = torch.linalg.inv(world_view64)[3, :3]
    center = center64.to(dtype=K.dtype).contiguous()

    residual64 = R.to(torch.float64) @ center64 + t.to(torch.float64)
    residual = float(residual64.abs().max().item())
    scale = max(
        1.0,
        float(t.to(torch.float64).abs().max().item()),
        float(center64.abs().max().item()),
    )
    # Relative validation of the actual camera equation.  This catches a
    # transposed/inverted extrinsic convention while accepting normal DTU
    # text precision.
    if not math.isfinite(residual) or residual > 5e-7 * scale + 1e-7:
        raise RuntimeError(
            f"Camera-centre solve residual is too large: "
            f"residual={residual:.6g}, scale={scale:.6g}"
        )
    return RasterCamera(
        H=H,
        W=W,
        tanfovx=math.tan(0.5 * fovx),
        tanfovy=math.tan(0.5 * fovy),
        world_view_transform=world_view,
        full_proj_transform=full_proj,
        camera_center=center,
        K=K,
        R=R,
        t=t,
        znear=znear,
        zfar=zfar,
    )


def project_world(points: torch.Tensor, camera: RasterCamera) -> tuple[torch.Tensor, torch.Tensor]:
    """Project world points to pixel-index coordinates and return camera z."""
    cam = points @ camera.R.T + camera.t
    z = cam[:, 2]
    uv_h = cam @ camera.K.T
    uv = uv_h[:, :2] / uv_h[:, 2:3].clamp_min(1e-12)
    return uv, z


def frustum_visible_ids(points: torch.Tensor, camera: RasterCamera,
                        margin: float = 0.08,
                        chunk: int = 1_000_000) -> torch.Tensor:
    """Conservative anchor-level frustum culling without changing geometry."""
    selected = []
    x0, x1 = -margin * camera.W, (1.0 + margin) * camera.W
    y0, y1 = -margin * camera.H, (1.0 + margin) * camera.H
    for start in range(0, len(points), chunk):
        p = points[start:start + chunk]
        uv, z = project_world(p, camera)
        mask = (
            (z > camera.znear)
            & (z < camera.zfar)
            & (uv[:, 0] >= x0)
            & (uv[:, 0] < x1)
            & (uv[:, 1] >= y0)
            & (uv[:, 1] < y1)
        )
        ids = torch.where(mask)[0]
        if len(ids):
            selected.append(ids + start)
    if not selected:
        return torch.empty((0,), dtype=torch.long, device=points.device)
    return torch.cat(selected).contiguous()
