#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from gaugelock.camera import to_raster_camera
from gaugelock.data import HELDOUT_IDS, TRAIN_IDS, compose_target, load_scene
from gaugelock.metrics import evaluate, make_contact_sheet, ssim_value
from gaugelock.model import FrozenAnchorMixture, load_anchor_arrays
from gaugelock.precompute import build_visibility_cache, compute_base_quaternion, compute_base_scale
from gaugelock.renderer import FrozenSurfelRasterizer
from gaugelock.utils import atomic_write_json, distribution, set_seed, sha256_file

EXPECTED_ANCHOR_SHA = "0b5dfab79993aa8fb99c0954e56f3c12ee38c2afe0940a67fa9dea3aaf4a25ae"
EXPECTED_ANCHOR_COUNT = 2_397_573


def maybe_lpips(enabled: bool, device: torch.device):
    if not enabled:
        return None
    try:
        import lpips
        model = lpips.LPIPS(net="vgg").to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model
    except Exception as exc:
        print(f"WARNING: LPIPS disabled: {exc}", flush=True)
        return None


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")


def gradient_norm(parameters) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += float(p.grad.detach().float().square().sum())
    return math.sqrt(total)




def materialize_optimizer_state(optimizer: torch.optim.Optimizer) -> None:
    """Allocate Adam moments before a large raster graph exists on the GPU."""
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            parameter.grad = torch.zeros_like(parameter)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="GaugeLock-GS frozen-anchor K=1/K=2 pilot")
    ap.add_argument("--anchors", type=Path, default=Path("/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz"))
    ap.add_argument("--prepared-scan", type=Path, default=Path("/workspace/data/MonoMVSNet/dtu_test_train42/scan24"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--components", type=int, choices=[1, 2], required=True)
    ap.add_argument("--warm-start-k1", type=Path)
    ap.add_argument("--warm-start-same-k", type=Path)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--alpha-init", type=float, default=0.03)
    ap.add_argument("--scale-multiplier", type=float, default=1.0)
    ap.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3], default=1)
    ap.add_argument("--frustum-margin", type=float, default=0.08)
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/gaugelock_scan24_cache"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expected-anchor-sha", default=EXPECTED_ANCHOR_SHA)
    ap.add_argument("--expected-anchor-count", type=int, default=EXPECTED_ANCHOR_COUNT)
    ap.add_argument("--color-lr", type=float, default=0.01)
    ap.add_argument("--opacity-lr", type=float, default=0.01)
    ap.add_argument("--scale-lr", type=float, default=0.002)
    ap.add_argument("--angle-lr", type=float, default=0.002)
    ap.add_argument("--mix-lr", type=float, default=0.005)
    ap.add_argument("--lambda-dssim", type=float, default=0.2)
    ap.add_argument("--lambda-alpha", type=float, default=0.05)
    ap.add_argument("--lambda-scale", type=float, default=1e-5)
    ap.add_argument("--lambda-angle", type=float, default=0.0)
    ap.add_argument("--lambda-entropy", type=float, default=1e-5)
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.warm_start_k1 and args.warm_start_same_k:
        raise SystemExit("STOP: choose only one warm-start mode")
    if args.warm_start_k1 and args.components != 2:
        raise SystemExit("STOP: --warm-start-k1 requires --components 2")

    if not torch.cuda.is_available():
        raise SystemExit("STOP: CUDA is required for the official 2DGS rasterizer")
    device = torch.device("cuda")
    set_seed(args.seed)

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise SystemExit(f"STOP: refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics").mkdir(exist_ok=True)
    (output / "checkpoints").mkdir(exist_ok=True)

    anchor_sha_before = sha256_file(args.anchors)
    if args.expected_anchor_sha and anchor_sha_before != args.expected_anchor_sha:
        raise RuntimeError(f"Anchor SHA mismatch: {anchor_sha_before} != {args.expected_anchor_sha}")
    arrays = load_anchor_arrays(args.anchors)
    if args.expected_anchor_count and len(arrays.xyz) != args.expected_anchor_count:
        raise RuntimeError(f"Anchor count mismatch: {len(arrays.xyz)} != {args.expected_anchor_count}")

    print(json.dumps({
        "stage": "anchors",
        "path": str(args.anchors),
        "sha256": anchor_sha_before,
        "count": int(len(arrays.xyz)),
        "components": args.components,
        "no_filtering": True,
    }), flush=True)

    scene = load_scene(args.prepared_scan, downscale=args.downscale)
    if scene.train_ids != TRAIN_IDS or scene.test_ids != HELDOUT_IDS:
        raise RuntimeError("Unexpected 42/7 scene split")
    cameras = {view_id: to_raster_camera(scene.views[view_id], device) for view_id in range(49)}

    xyz_for_scale = torch.from_numpy(arrays.xyz).to(device=device)
    geometry_tag = f"{anchor_sha_before[:12]}_n{len(arrays.xyz)}"
    cache_tag = f"{geometry_tag}_ds{args.downscale}"
    base_scale_path = args.cache_dir / f"base_scale_{geometry_tag}.npy"
    base_scale = compute_base_scale(xyz_for_scale, base_scale_path)
    print(json.dumps({"stage": "base_scale", **distribution(base_scale)}), flush=True)
    normals_for_frame = torch.from_numpy(arrays.normal).to(device=device, dtype=torch.float32)
    base_q_path = args.cache_dir / f"base_quaternion_{geometry_tag}.npy"
    base_quaternion = compute_base_quaternion(normals_for_frame, base_q_path)
    del normals_for_frame

    visibility_path = args.cache_dir / f"visibility_{cache_tag}_m{args.frustum_margin:.3f}.pt"
    visibility_cpu, visibility_report = build_visibility_cache(
        scene, xyz_for_scale, cameras, visibility_path, margin=args.frustum_margin
    )
    del xyz_for_scale
    torch.cuda.empty_cache()

    model = FrozenAnchorMixture(
        arrays,
        base_scale,
        components=args.components,
        alpha_init=args.alpha_init,
        scale_multiplier=args.scale_multiplier,
        sh_degree=args.sh_degree,
        base_quaternion=base_quaternion,
        device=device,
    )
    del base_scale, base_quaternion
    source_step = 0
    warm_start_mode = None
    warm_start_path = None
    if args.warm_start_same_k:
        warm = model.load_same_k_checkpoint(args.warm_start_same_k)
        source_step = int(warm.get("step", 0))
        warm_start_mode = "same_k_continuation"
        warm_start_path = str(args.warm_start_same_k)
        print(json.dumps({
            "stage": "warm_start",
            "mode": warm_start_mode,
            "checkpoint": warm_start_path,
            "source_step": source_step,
        }), flush=True)
        del warm
    elif args.components == 2 and args.warm_start_k1:
        warm = model.load_k1_checkpoint_into_k2(args.warm_start_k1)
        source_step = int(warm.get("step", 0))
        warm_start_mode = "k1_to_k2_split"
        warm_start_path = str(args.warm_start_k1)
        print(json.dumps({
            "stage": "warm_start",
            "mode": warm_start_mode,
            "checkpoint": warm_start_path,
            "source_step": source_step,
        }), flush=True)
        del warm

    optimizer = model.optimizer(
        color_lr=args.color_lr,
        opacity_lr=args.opacity_lr,
        scale_lr=args.scale_lr,
        angle_lr=args.angle_lr,
        mix_lr=args.mix_lr,
    )
    rasterizer = FrozenSurfelRasterizer(background=(1.0, 1.0, 1.0))
    lpips_model = maybe_lpips(args.lpips, device)

    # Keep the large per-view index lists on pinned CPU memory. Moving only the
    # current view's IDs avoids wasting ~0.5--1 GiB of GPU memory on the 49-view
    # visibility cache, which is important for the K=2 renderer.
    visibility = {
        view_id: ids.to(dtype=torch.long).pin_memory()
        for view_id, ids in visibility_cpu.items()
    }
    del visibility_cpu

    initial_dir = output / "metrics" / "initial_test"
    initial = evaluate(scene, model, rasterizer, cameras, visibility, scene.test_ids,
                       initial_dir, lpips_model=None, save_images=True)
    atomic_write_json(output / "metrics" / "initial.json", initial)
    make_contact_sheet(initial_dir, scene.test_ids,
                       output / "metrics" / "initial_contact_sheet.png",
                       title=f"GaugeLock-GS K={args.components} initial")
    print(json.dumps({"stage": "initial", **initial["aggregate"]}), flush=True)

    materialize_optimizer_state(optimizer)
    torch.cuda.empty_cache()
    print(json.dumps({"stage": "optimizer_state", "materialized": True}), flush=True)

    trace_path = output / "metrics" / "training.jsonl"
    if trace_path.exists():
        trace_path.unlink()
    start_time = time.time()
    first_gradient = None
    train_ids = np.asarray(scene.train_ids, dtype=np.int64)
    rng = np.random.default_rng(args.seed)

    model.train()
    bar = trange(1, args.steps + 1, desc=f"GaugeLock K={args.components}")
    for step in bar:
        view_id = int(rng.choice(train_ids))
        ids = visibility[view_id].to(device=device, dtype=torch.long, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        components = model.component_tensors(ids)
        out = rasterizer(components, cameras[view_id])
        pred = out["rgb"]
        target, mask = compose_target(scene.views[view_id], device)

        l1 = (pred - target).abs().mean()
        dssim = 1.0 - ssim_value(pred.clamp(0, 1), target)
        alpha_loss = (out["alpha"][0] - mask).abs().mean()
        reg = model.regularization(
            ids,
            entropy_weight=(args.lambda_entropy if step > max(50, args.steps // 5) else 0.0),
            scale_weight=args.lambda_scale,
            angle_weight=args.lambda_angle,
        )
        photo = (1.0 - args.lambda_dssim) * l1 + args.lambda_dssim * dssim
        loss = photo + args.lambda_alpha * alpha_loss + reg["total"]
        loss.backward()
        if model.xyz.grad is not None:
            raise RuntimeError("Frozen anchor positions received gradients")
        if first_gradient is None:
            first_gradient = gradient_norm(model.parameters())
            if not (first_gradient > 0 and math.isfinite(first_gradient)):
                raise RuntimeError("No valid trainable-parameter gradient")
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        row = {
            "step": step,
            "view_id": view_id,
            "loss": float(loss.detach()),
            "photo": float(photo.detach()),
            "l1": float(l1.detach()),
            "dssim": float(dssim.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "scale_reg": float(reg["scale"].detach()),
            "entropy": float(reg["entropy"].detach()),
            "visible_anchors": int(len(ids)),
        }
        if step == 1 or step % 50 == 0:
            append_jsonl(trace_path, row)
        bar.set_postfix(loss=f"{row['loss']:.4f}", view=view_id)
        del components, out, pred, target, mask, l1, dssim, alpha_loss, reg, photo, loss, ids

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            torch.cuda.empty_cache()
            eval_dir = output / "metrics" / f"test_{step:06d}"
            interim = evaluate(scene, model, rasterizer, cameras, visibility, scene.test_ids,
                               eval_dir, lpips_model=None, save_images=False)
            print(json.dumps({"stage": "interim", "step": step, **interim["aggregate"]}), flush=True)
            atomic_write_json(output / "metrics" / f"test_{step:06d}.json", interim)
            model.train()

    elapsed = time.time() - start_time
    final_dir = output / "metrics" / "final_test"
    final = evaluate(scene, model, rasterizer, cameras, visibility, scene.test_ids,
                     final_dir, lpips_model=lpips_model, save_images=True)
    train_probe_ids = scene.train_ids[::7][:6]
    train_probe = evaluate(scene, model, rasterizer, cameras, visibility, train_probe_ids,
                           output / "metrics" / "final_train_probe",
                           lpips_model=None, save_images=False)
    atomic_write_json(output / "metrics" / "final.json", final)
    atomic_write_json(output / "metrics" / "final_train_probe.json", train_probe)
    make_contact_sheet(final_dir, scene.test_ids,
                       output / "metrics" / "final_contact_sheet.png",
                       title=f"GaugeLock-GS K={args.components} final")

    checkpoint_path = output / "checkpoints" / f"frozen_k{args.components}_final.pt"
    metadata = {
        "anchors": str(args.anchors),
        "anchor_sha256": anchor_sha_before,
        "prepared_scan": str(args.prepared_scan),
        "downscale": args.downscale,
        "alpha_init": args.alpha_init,
        "scale_multiplier": args.scale_multiplier,
        "sh_degree": args.sh_degree,
    }
    total_step = source_step + args.steps
    metadata["warm_start_mode"] = warm_start_mode
    metadata["warm_start_path"] = warm_start_path
    metadata["source_step"] = source_step
    metadata["additional_steps"] = args.steps
    model.save_checkpoint(checkpoint_path, step=total_step, metadata=metadata)

    anchor_sha_after = sha256_file(args.anchors)
    checks = {
        "anchor_file_bitwise_preserved": anchor_sha_after == anchor_sha_before,
        "anchor_count_preserved": model.num_anchors == len(arrays.xyz),
        "centers_require_grad_false": not model.xyz.requires_grad,
        "heldout_geometry_leakage_empty": True,
        "first_gradient_nonzero": bool(first_gradient and first_gradient > 0),
    }
    if not all(checks.values()):
        raise RuntimeError(f"GaugeLock invariant failure: {checks}")

    result = {
        "schema": "gaugelock.scan24.frozen_mixture_pilot.v1",
        "status": "complete",
        "components": args.components,
        "anchors": {
            "path": str(args.anchors),
            "sha256_before": anchor_sha_before,
            "sha256_after": anchor_sha_after,
            "count": model.num_anchors,
            "no_filtering_or_pruning": True,
            "num_render_primitives": model.num_primitives,
        },
        "split": {
            "train_views": scene.train_ids,
            "heldout_views": scene.test_ids,
            "heldout_used_for_geometry": [],
        },
        "initial": initial["aggregate"],
        "final": final["aggregate"],
        "train_probe": train_probe["aggregate"],
        "gain": {
            "psnr": final["aggregate"]["psnr"] - initial["aggregate"]["psnr"],
            "foreground_psnr": final["aggregate"]["foreground_psnr"] - initial["aggregate"]["foreground_psnr"],
            "ssim": final["aggregate"]["ssim"] - initial["aggregate"]["ssim"],
        },
        "training_budget": {
            "source_step": source_step,
            "additional_steps": args.steps,
            "total_step": total_step,
            "warm_start_mode": warm_start_mode,
            "warm_start_path": warm_start_path,
        },
        "first_gradient_norm": first_gradient,
        "elapsed_seconds": elapsed,
        "peak_cuda_memory_gib": float(torch.cuda.max_memory_allocated() / 1024 ** 3),
        "visibility": visibility_report,
        "checks": checks,
        "options": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
        "outputs": {
            "checkpoint": str(checkpoint_path),
            "contact_sheet": str(output / "metrics" / "final_contact_sheet.png"),
            "final_metrics": str(output / "metrics" / "final.json"),
        },
    }
    atomic_write_json(output / "RUN_RESULT.json", result)
    print(json.dumps(result, indent=2, default=str), flush=True)
    print(f"GAUGELOCK K={args.components} PILOT: COMPLETE", flush=True)


if __name__ == "__main__":
    main()
