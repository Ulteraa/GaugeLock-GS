from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .camera import frustum_visible_ids, to_raster_camera
from .data import Scene
from .utils import atomic_write_json, distribution
from .model import base_quaternions_from_normals


def compute_base_scale(xyz: torch.Tensor, cache_path: Path) -> torch.Tensor:
    """Nearest-neighbor tangent scale using the official 2DGS simple-knn CUDA op."""
    if cache_path.exists():
        scale = torch.from_numpy(np.load(cache_path)).to(device=xyz.device, dtype=torch.float32)
        if len(scale) != len(xyz):
            raise RuntimeError("Cached base-scale length mismatch")
        return scale
    try:
        from simple_knn._C import distCUDA2
    except Exception as exc:  # pragma: no cover - CUDA extension
        raise RuntimeError("simple_knn is unavailable; run install_backend.sh") from exc
    with torch.no_grad():
        dist2 = distCUDA2(xyz.contiguous()).clamp_min(1e-10)
        scale = torch.sqrt(dist2)
        # Robustly cap only pathological spacing; this changes primitive shape
        # initialization, never the frozen anchor locations.
        sample = scale[::max(1, len(scale) // 200_000)].detach().cpu().numpy()
        lo = max(float(np.quantile(sample, 0.001)) * 0.5, 1e-4)
        hi = max(float(np.quantile(sample, 0.999)) * 2.0, lo * 2.0)
        scale = scale.clamp(lo, hi)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, scale.detach().cpu().numpy().astype(np.float32))
    return scale



def compute_base_quaternion(normals: torch.Tensor, cache_path: Path) -> torch.Tensor:
    if cache_path.exists():
        q = torch.from_numpy(np.load(cache_path)).to(device=normals.device, dtype=torch.float32)
        if q.shape != (len(normals), 4):
            raise RuntimeError("Cached base-quaternion shape mismatch")
        return q
    with torch.no_grad():
        q = base_quaternions_from_normals(normals)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, q.detach().cpu().numpy().astype(np.float32))
    return q

def build_visibility_cache(scene: Scene, xyz: torch.Tensor,
                           cameras: dict[int, object], cache_path: Path,
                           margin: float = 0.08) -> tuple[dict[int, torch.Tensor], dict]:
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        ids = {int(k): v.long() for k, v in payload["ids"].items()}
        if set(ids) != set(range(49)):
            raise RuntimeError("Visibility cache is incomplete")
        return ids, payload["report"]

    ids_cpu: dict[int, torch.Tensor] = {}
    rows = []
    with torch.no_grad():
        for view_id in range(49):
            ids = frustum_visible_ids(xyz, cameras[view_id], margin=margin)
            ids_cpu[view_id] = ids.detach().cpu().to(torch.int32)
            rows.append({
                "view_id": view_id,
                "visible_anchors": int(len(ids)),
                "visible_fraction": float(len(ids) / len(xyz)),
            })
            print(json.dumps({"stage": "frustum", **rows[-1]}), flush=True)
    report = {
        "schema": "gaugelock.visibility_cache.v1",
        "margin": float(margin),
        "anchors": int(len(xyz)),
        "per_view": rows,
        "visible_distribution": distribution(np.array([r["visible_anchors"] for r in rows])),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids_cpu, "report": report}, cache_path)
    atomic_write_json(cache_path.with_suffix(".json"), report)
    return {k: v.long() for k, v in ids_cpu.items()}, report
