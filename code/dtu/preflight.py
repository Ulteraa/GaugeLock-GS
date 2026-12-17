#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gaugelock.camera import project_world, to_raster_camera
from gaugelock.data import HELDOUT_IDS, TRAIN_IDS, load_scene, read_cam_file, read_pair_file
from gaugelock.model import load_anchor_arrays
from gaugelock.renderer import FrozenSurfelRasterizer
from gaugelock.data import View
from gaugelock.utils import sha256_file

EXPECTED_SHA = "0b5dfab79993aa8fb99c0954e56f3c12ee38c2afe0940a67fa9dea3aaf4a25ae"
EXPECTED_COUNT = 2_397_573


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", type=Path, default=Path("/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz"))
    ap.add_argument("--prepared-scan", type=Path, default=Path("/workspace/data/MonoMVSNet/dtu_test_train42/scan24"))
    ap.add_argument("--monomvs-output", type=Path, default=Path("/workspace/monomvsnet_scan24_train42_n9"))
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("STOP: CUDA unavailable")
    try:
        import diff_surfel_rasterization
        from simple_knn._C import distCUDA2
    except Exception as exc:
        raise SystemExit(f"STOP: GaugeLock CUDA backend unavailable: {exc}")

    arrays = load_anchor_arrays(args.anchors)
    digest = sha256_file(args.anchors)
    if digest != EXPECTED_SHA:
        raise RuntimeError(f"Unexpected anchors SHA256: {digest}")
    if len(arrays.xyz) != EXPECTED_COUNT:
        raise RuntimeError(f"Unexpected anchor count: {len(arrays.xyz)}")

    scene = load_scene(args.prepared_scan, downscale=1)
    rows = read_pair_file(scene.pair_path)
    refs = [r for r, _ in rows]
    sources = [s for _, src in rows for s in src]
    leakage = sorted(set(refs + sources).intersection(HELDOUT_IDS))
    if refs != TRAIN_IDS or leakage:
        raise RuntimeError(f"42/7 leakage check failed: refs={len(refs)}, leakage={leakage}")

    # Verify our camera preprocessing exactly matches the camera saved by the
    # executed MonoMVSNet run for a training view.
    saved_cam = args.monomvs_output / "scan24" / "cams" / "00000001_cam.txt"
    camera_error = None
    if saved_cam.exists():
        K_saved, E_saved = read_cam_file(saved_cam)
        view = scene.views[1]
        camera_error = {
            "intrinsic_max_abs": float(np.max(np.abs(K_saved - view.K.numpy()))),
            "extrinsic_max_abs": float(np.max(np.abs(E_saved[:3, :4] - np.c_[view.R.numpy(), view.t.numpy()]))),
        }
        if camera_error["intrinsic_max_abs"] > 1e-3 or camera_error["extrinsic_max_abs"] > 1e-5:
            raise RuntimeError(f"MonoMVS camera reproduction failed: {camera_error}")

    # Pixel-center projection regression.
    device = torch.device("cuda")
    cam = to_raster_camera(scene.views[1], device)
    center = torch.from_numpy(arrays.xyz[:4096]).to(device)
    uv, z = project_world(center, cam)
    finite = torch.isfinite(uv).all(dim=-1) & torch.isfinite(z)
    if not bool(finite.all()):
        raise RuntimeError("Camera projection produced non-finite values")


    # Actual native 2DGS CUDA forward/backward smoke with frozen means.
    tiny_view = View(
        view_id=999, name="tiny",
        image=torch.ones(3, 64, 64), mask=torch.ones(64, 64),
        K=torch.tensor([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]]),
        R=torch.eye(3), t=torch.zeros(3), H=64, W=64,
    )
    tiny_cam = to_raster_camera(tiny_view, device, znear=0.1, zfar=10.0)
    tiny = {
        "means3D": torch.tensor([[-0.15, 0.0, 2.0], [0.15, 0.0, 2.0]], device=device),
        "scales": torch.full((2, 2), 0.12, device=device, requires_grad=True),
        "rotations": torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], device=device, requires_grad=True),
        "opacities": torch.full((2, 1), 0.5, device=device, requires_grad=True),
        "colors": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], device=device, requires_grad=True),
    }
    raster = FrozenSurfelRasterizer(validate_inputs=True)
    tiny_out = raster(tiny, tiny_cam)
    tiny_loss = tiny_out["rgb"].mean() + tiny_out["alpha"].mean()
    tiny_loss.backward()
    if tiny["means3D"].grad is not None:
        raise RuntimeError("Frozen synthetic means received gradients")
    for key in ("scales", "rotations", "opacities", "colors"):
        grad = tiny[key].grad
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f"Native rasterizer gradient smoke failed for {key}")

    # CUDA kNN smoke on a deterministic subset.
    subset = torch.from_numpy(arrays.xyz[::max(1, len(arrays.xyz)//10000)][:10000]).to(device)
    d2 = distCUDA2(subset.contiguous())
    if not torch.isfinite(d2).all() or not bool((d2 >= 0).all()):
        raise RuntimeError("simple_knn CUDA smoke failed")

    report = {
        "schema": "gaugelock.scan24.preflight.v1",
        "status": "pass",
        "cuda": True,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "anchors": int(len(arrays.xyz)),
        "anchor_sha256": digest,
        "train_references": len(refs),
        "heldout_views": HELDOUT_IDS,
        "heldout_references": sorted(set(refs).intersection(HELDOUT_IDS)),
        "heldout_sources": sorted(set(sources).intersection(HELDOUT_IDS)),
        "min_sources": min(len(src) for _, src in rows),
        "camera_reproduction": camera_error,
        "working_resolution": [scene.views[1].W, scene.views[1].H],
        "native_rasterizer": True,
        "native_rasterizer_forward_backward": True,
    }
    print(json.dumps(report, indent=2))
    print("GAUGELOCK SCAN24 PREFLIGHT: PASS")


if __name__ == "__main__":
    main()
