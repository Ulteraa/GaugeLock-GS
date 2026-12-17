#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from gaugelock.camera import frustum_visible_ids, to_raster_camera
from gaugelock.data import compose_target, load_scene
from gaugelock.metrics import silhouette_confusion, ssim_value
from gaugelock.model import FrozenAnchorMixture, load_anchor_arrays
from gaugelock.precompute import compute_base_quaternion, compute_base_scale
from gaugelock.renderer import FrozenSurfelRasterizer
from gaugelock.utils import atomic_write_json, psnr, save_gray, save_rgb, sha256_file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors", type=Path, default=Path("/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz"))
    ap.add_argument("--prepared-scan", type=Path, default=Path("/workspace/data/MonoMVSNet/dtu_test_train42/scan24"))
    ap.add_argument("--components", type=int, choices=[1, 2], required=True)
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--sh-degree", type=int, default=1)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    device = torch.device("cuda")
    args.output.mkdir(parents=True, exist_ok=True)
    arrays = load_anchor_arrays(args.anchors)
    scene = load_scene(args.prepared_scan, downscale=args.downscale)
    view = scene.views[args.view]
    camera = to_raster_camera(view, device)
    xyz = torch.from_numpy(arrays.xyz).to(device)
    scale = compute_base_scale(
        xyz,
        Path("/workspace/gaugelock_scan24_cache")
        / f"base_scale_{sha256_file(args.anchors)[:12]}_n{len(arrays.xyz)}.npy",
    )
    ids = frustum_visible_ids(xyz, camera, margin=0.08)
    del xyz
    normals = torch.from_numpy(arrays.normal).to(device=device, dtype=torch.float32)
    base_q = compute_base_quaternion(
        normals,
        Path("/workspace/gaugelock_scan24_cache")
        / f"base_quaternion_{sha256_file(args.anchors)[:12]}_n{len(arrays.xyz)}.npy",
    )
    model = FrozenAnchorMixture(arrays, scale, components=args.components,
                                alpha_init=0.03, sh_degree=args.sh_degree,
                                base_quaternion=base_q, device=device).eval()
    raster = FrozenSurfelRasterizer()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = raster(model.component_tensors(ids), camera)
        pred = out["rgb"].clamp(0, 1)
        target, mask = compose_target(view, device)
    conf = silhouette_confusion(out["alpha"][0] > 0.5, mask > 0.5)
    report = {
        "schema": "gaugelock.real_smoke.v1",
        "status": "pass",
        "components": args.components,
        "view": args.view,
        "resolution": [view.W, view.H],
        "anchors_total": len(arrays.xyz),
        "anchors_visible": int(len(ids)),
        "primitives_visible": int(len(ids) * args.components),
        "psnr": psnr(pred, target),
        "foreground_psnr": psnr(pred, target, mask),
        "ssim": float(ssim_value(pred, target)),
        "alpha_iou": conf["iou"],
        "peak_cuda_memory_gib": float(torch.cuda.max_memory_allocated() / 1024**3),
    }
    save_rgb(args.output / "rgb.png", pred)
    save_rgb(args.output / "gt.png", target)
    save_gray(args.output / "alpha.png", out["alpha"])
    atomic_write_json(args.output / "SMOKE_RESULT.json", report)
    print(json.dumps(report, indent=2))
    print(f"GAUGELOCK REAL K={args.components} SMOKE: PASS")


if __name__ == "__main__":
    main()
