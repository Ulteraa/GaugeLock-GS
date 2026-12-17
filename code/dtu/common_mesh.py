#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


TRAIN_IDS = [i for i in range(49) if i not in [0, 8, 16, 24, 32, 40, 48]]
HELDOUT_IDS = [0, 8, 16, 24, 32, 40, 48]
METHODS = ["fixed_r0", "fixed_r0p10", "fixed_r0p25", "fixed_rinf", "matched_2dgs"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def focus_point_fn(poses: np.ndarray) -> np.ndarray:
    """Same least-squares camera-focus construction used by official 2DGS."""
    directions = poses[:, :3, 2:3]
    origins = poses[:, :3, 3:4]
    m = np.eye(3)[None, ...] - directions * np.transpose(directions, (0, 2, 1))
    mt_m = np.transpose(m, (0, 2, 1)) @ m
    a = mt_m.mean(axis=0)
    b = (mt_m @ origins).mean(axis=0)
    return np.linalg.solve(a, b)[:, 0]


def tsdf_parameters(scene, mesh_res: int = 1024) -> dict:
    c2ws = []
    for vid in TRAIN_IDS:
        view = scene.views[vid]
        E = np.eye(4, dtype=np.float64)
        E[:3, :3] = view.R.cpu().numpy().astype(np.float64)
        E[:3, 3] = view.t.cpu().numpy().astype(np.float64)
        c2ws.append(np.linalg.inv(E))
    c2ws = np.stack(c2ws, axis=0)
    poses = c2ws[:, :3, :] @ np.diag([1.0, -1.0, -1.0, 1.0])
    focus = focus_point_fn(poses)
    radius = float(np.linalg.norm(c2ws[:, :3, 3] - focus[None, :], axis=-1).min())
    if not np.isfinite(radius) or radius <= 0:
        raise RuntimeError(f"Invalid train-camera focus radius: {radius}")
    depth_trunc = 2.0 * radius
    voxel = depth_trunc / float(mesh_res)
    sdf = 5.0 * voxel
    return {
        "camera_focus": focus.tolist(),
        "camera_focus_radius": radius,
        "depth_trunc": depth_trunc,
        "mesh_res": int(mesh_res),
        "voxel_size": voxel,
        "sdf_trunc": sdf,
    }


def resolve_gaugelock_run(scan: int, method: str) -> Path:
    if scan == 24:
        mapping = {
            "fixed_r0": "/workspace/gaugelock_alpha0_r0_20260812_211250",
            "fixed_r0p10": "/workspace/gaugelock_alpha0_r0p10_20260812_211250",
            "fixed_r0p25": "/workspace/gaugelock_alpha0_r0p25_20260812_211250",
            "fixed_rinf": "/workspace/gaugelock_alpha0_rinf_20260812_211250",
        }
        return Path(mapping[method])
    return Path(f"/workspace/gaugelock_multiscan/scan{scan}/{method}")


def checkpoint_path(run: Path) -> Path:
    cands = [
        run / "checkpoints" / "alpha_ablation40k_final.pt",
        run / "checkpoints" / "bounded_center_k1_final.pt",
    ]
    for p in cands:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No completed 40K GaugeLock checkpoint in {run}. "
        "Expected alpha_ablation40k_final.pt or bounded_center_k1_final.pt"
    )


def copy_saved_parameters(model, state: dict) -> None:
    required = [
        "log_scale_delta",
        "angle",
        "total_opacity_logit",
        "mix_logits",
        "sh_coeffs",
        "xyz_delta",
    ]
    missing = [k for k in required if k not in state]
    if missing:
        raise RuntimeError(f"Checkpoint missing model tensors: {missing}")
    with torch.no_grad():
        for name in required:
            dst = getattr(model, name)
            src = state[name]
            if tuple(dst.shape) != tuple(src.shape):
                raise RuntimeError(
                    f"Shape mismatch for {name}: model={tuple(dst.shape)} checkpoint={tuple(src.shape)}"
                )
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


def save_depth_bundle(out_dir: Path, vid: int, depth: np.ndarray, rgb: np.ndarray, alpha: np.ndarray, mask: np.ndarray):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / f"view_{vid:02d}.npz",
        depth=depth.astype(np.float32),
        rgb=np.clip(rgb, 0.0, 1.0).astype(np.float32),
        alpha=np.clip(alpha, 0.0, 1.0).astype(np.float32),
        object_mask=mask.astype(np.uint8),
    )


@torch.no_grad()
def render_gaugelock(scan: int, method: str, output: Path, project: Path, mesh_res: int,
                     run_override=None, anchors_override=None, prepared_override=None, cache_override=None):
    sys.path.insert(0, str(project))
    from gaugelock.camera import frustum_visible_ids, to_raster_camera
    from gaugelock.data import load_scene
    from gaugelock.model import load_anchor_arrays
    from gaugelock.bounded import BoundedAnchorControl
    from gaugelock.precompute import compute_base_quaternion, compute_base_scale
    from gaugelock.renderer import FrozenSurfelRasterizer
    from gaugelock.utils import sha256_file as gl_sha

    run = run_override or resolve_gaugelock_run(scan, method)
    rr_path = run / "RUN_RESULT.json"
    if not rr_path.is_file():
        raise FileNotFoundError(
            f"Missing {rr_path}. For Scan24 rho=0.10/0.25/inf restore the exact alpha=0 "
            "40K run from gaugelock_old_scan24_experiments.tar."
        )
    rr = json.loads(rr_path.read_text())
    if rr.get("status") != "complete":
        raise RuntimeError(f"Run is not complete: {rr_path}")
    opts = rr.get("options", {})
    if int(opts.get("steps", -1)) != 40000:
        raise RuntimeError(f"GaugeLock mesh source must be exact 40K: {rr_path}")
    if float(opts.get("lambda_alpha", -1)) != 0.0:
        raise RuntimeError(f"GaugeLock mesh source must use lambda_alpha=0: {rr_path}")
    if int(opts.get("seed", -1)) != 1:
        raise RuntimeError(f"GaugeLock main mesh source must use seed=1: {rr_path}")

    anchors = anchors_override or Path(f"/workspace/monomvsnet_scan{scan}_train42_n9/anchors_frozen.npz")
    prep = prepared_override or Path(f"/workspace/data/MonoMVSNet/dtu_test_train42/scan{scan}")
    arrays = load_anchor_arrays(anchors)
    scene = load_scene(prep, downscale=2)
    if scene.train_ids != TRAIN_IDS or scene.test_ids != HELDOUT_IDS:
        raise RuntimeError("Unexpected 42/7 split")
    params = tsdf_parameters(scene, mesh_res=mesh_res)

    anchor_sha = gl_sha(anchors)
    run_sha = rr.get("anchors", {}).get("sha256_before") or opts.get("expected_anchor_sha")
    if run_sha and run_sha != anchor_sha:
        raise RuntimeError(f"Anchor SHA mismatch for scan{scan} {method}")

    dev = torch.device("cuda")
    xyz = torch.from_numpy(arrays.xyz).to(dev)
    cache = cache_override or Path(f"/workspace/gaugelock_common_mesh/cache/scan{scan}")
    cache.mkdir(parents=True, exist_ok=True)
    tag = f"{anchor_sha[:12]}_n{len(arrays.xyz)}"
    base_scale = compute_base_scale(xyz, cache / f"base_scale_{tag}.npy")
    normals = torch.from_numpy(arrays.normal).to(dev, dtype=torch.float32)
    base_q = compute_base_quaternion(normals, cache / f"base_quaternion_{tag}.npy")
    del normals

    radius = opts.get("radius_mm", math.inf)
    try:
        radius = float(radius)
    except Exception:
        radius = math.inf
    model = BoundedAnchorControl(
        arrays,
        base_scale,
        components=1,
        alpha_init=float(opts.get("alpha_init", 0.03)),
        scale_multiplier=float(opts.get("scale_multiplier", 1.0)),
        sh_degree=int(opts.get("sh_degree", 1)),
        base_quaternion=base_q,
        device=dev,
        radius_mm=radius,
    )
    del base_scale, base_q

    ckpt_path = checkpoint_path(run)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if int(ckpt.get("step", -1)) != 40000:
        raise RuntimeError(f"Checkpoint is not exact 40K: {ckpt_path}")
    if int(ckpt.get("num_anchors", -1)) != len(arrays.xyz):
        raise RuntimeError("Checkpoint anchor count mismatch")
    copy_saved_parameters(model, ckpt["model"])
    model.eval()

    sig = inspect.signature(FrozenSurfelRasterizer)
    kwargs = {"background": (1.0, 1.0, 1.0)}
    if "allow_trainable_centers" in sig.parameters:
        kwargs["allow_trainable_centers"] = True
    raster = FrozenSurfelRasterizer(**kwargs)
    cameras = {i: to_raster_camera(scene.views[i], dev) for i in TRAIN_IDS}
    moved_xyz = model.xyz + model.xyz_delta

    depth_dir = output / "depth"
    rows = []
    for vid in TRAIN_IDS:
        ids = frustum_visible_ids(moved_xyz, cameras[vid], margin=0.08)
        comp = model.component_tensors(ids)
        pkg = raster(comp, cameras[vid])
        depth = pkg["depth_median"][0]
        alpha = pkg["alpha"][0]
        rgb = pkg["rgb"]
        mask = scene.views[vid].mask.to(dev) > 0.5

        valid = torch.isfinite(depth) & (depth > 0) & mask
        d = torch.where(valid, depth, torch.zeros_like(depth)).float().cpu().numpy()
        a = alpha.float().cpu().numpy()
        c = rgb.permute(1, 2, 0).float().cpu().numpy()
        m = mask.cpu().numpy()
        save_depth_bundle(depth_dir, vid, d, c, a, m)
        rows.append({
            "view_id": vid,
            "valid_fraction": float(valid.float().mean().cpu()),
            "alpha_mean_inside_object": float(alpha[mask].mean().cpu()) if mask.any() else 0.0,
            "visible_gaussians": int(len(ids)),
        })
        del ids, comp, pkg, depth, alpha, rgb, mask, valid
        torch.cuda.empty_cache()

    return {
        "source_kind": "gaugelock_checkpoint",
        "source_run": str(run),
        "source_run_result": str(rr_path),
        "source_checkpoint": str(ckpt_path),
        "source_checkpoint_sha256": sha256_file(ckpt_path),
        "source_anchor_sha256": anchor_sha,
        "source_step": 40000,
        "source_seed": 1,
        "lambda_alpha": 0.0,
        "radius_mm": radius,
        "tsdf": params,
        "render_rows": rows,
        "scene": scene,
    }


@torch.no_grad()
def render_2dgs(scan: int, output: Path, project: Path, legacy: Path, repo: Path, mesh_res: int):
    # Common scene/masks/camera metadata from GaugeLock loader.
    sys.path.insert(0, str(project))
    from gaugelock.data import load_scene
    scene = load_scene(
        Path(f"/workspace/data/MonoMVSNet/dtu_test_train42/scan{scan}"),
        downscale=2,
    )
    params = tsdf_parameters(scene, mesh_res=mesh_res)

    # Exact camera convention and model loader from the already-validated matched 2DGS harness.
    sys.path.insert(0, str(legacy))
    sys.path.insert(0, str(repo))
    from exp3_core import load_views, to_camera
    from scene.gaussian_model import GaussianModel
    from gaussian_renderer import render

    run = Path(f"/workspace/gaugelock_2dgs_multiscan/scan{scan}")
    rr_path = run / "RUN_RESULT.json"
    model_ply = run / "model" / "final_2dgs.ply"
    if not rr_path.is_file() or not model_ply.is_file():
        raise FileNotFoundError(f"Missing completed matched 2DGS source for scan{scan}: {run}")
    rr = json.loads(rr_path.read_text())
    if rr.get("status") != "complete":
        raise RuntimeError(f"2DGS run incomplete: {rr_path}")
    if rr.get("variant") != "mvs_full_nodensify":
        raise RuntimeError("Expected matched 2DGS-MVS-full/no-densify")
    if int(rr.get("training", {}).get("iterations", -1)) != 30000:
        raise RuntimeError("Expected exact 30K matched 2DGS endpoint")
    if int(rr.get("training", {}).get("seed", -1)) != 0:
        raise RuntimeError("Expected matched 2DGS seed0 endpoint")
    if int(rr.get("sh_degree", -1)) != 1:
        raise RuntimeError("Expected matched 2DGS SH1")

    views2 = load_views(
        Path(f"/workspace/data/MonoMVSNet/dtu_test_train42/scan{scan}"),
        downscale=2,
    )
    cams = {i: to_camera(views2[i]) for i in TRAIN_IDS}
    g = GaussianModel(1)
    g.load_ply(str(model_ply))
    g.active_sh_degree = min(1, int(getattr(g, "max_sh_degree", 1)))
    pipe = SimpleNamespace(
        convert_SHs_python=False,
        compute_cov3D_python=False,
        depth_ratio=1.0,  # exact median depth
        debug=False,
    )
    bg = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32, device="cuda")

    depth_dir = output / "depth"
    rows = []
    for vid in TRAIN_IDS:
        pkg = render(cams[vid], g, pipe, bg)
        if "surf_depth" not in pkg or "rend_alpha" not in pkg:
            raise RuntimeError("2DGS renderer did not expose surf_depth/rend_alpha")
        depth = pkg["surf_depth"][0]
        alpha = pkg["rend_alpha"][0]
        rgb = pkg["render"]
        mask = scene.views[vid].mask.to("cuda") > 0.5
        valid = torch.isfinite(depth) & (depth > 0) & mask
        d = torch.where(valid, depth, torch.zeros_like(depth)).float().cpu().numpy()
        a = alpha.float().cpu().numpy()
        c = rgb.permute(1, 2, 0).float().cpu().numpy()
        m = mask.cpu().numpy()
        save_depth_bundle(depth_dir, vid, d, c, a, m)
        rows.append({
            "view_id": vid,
            "valid_fraction": float(valid.float().mean().cpu()),
            "alpha_mean_inside_object": float(alpha[mask].mean().cpu()) if mask.any() else 0.0,
            "gaussians": int(g.get_xyz.shape[0]),
        })
        del pkg, depth, alpha, rgb, mask, valid
        torch.cuda.empty_cache()

    return {
        "source_kind": "matched_official_2dgs_ply",
        "source_run": str(run),
        "source_run_result": str(rr_path),
        "source_model_ply": str(model_ply),
        "source_model_sha256": sha256_file(model_ply),
        "source_step": 30000,
        "source_seed": 0,
        "sh_degree": 1,
        "densification": False,
        "depth_ratio": 1.0,
        "tsdf": params,
        "render_rows": rows,
        "scene": scene,
    }


def o3d_intrinsic(view):
    import open3d as o3d
    K = view.K.cpu().numpy()
    return o3d.camera.PinholeCameraIntrinsic(
        int(view.W), int(view.H),
        float(K[0, 0]), float(K[1, 1]),
        float(K[0, 2]), float(K[1, 2]),
    )


def o3d_extrinsic(view):
    E = np.eye(4, dtype=np.float64)
    E[:3, :3] = view.R.cpu().numpy().astype(np.float64)
    E[:3, 3] = view.t.cpu().numpy().astype(np.float64)
    return E


def mesh_stats(mesh) -> dict:
    import open3d as o3d
    v = np.asarray(mesh.vertices)
    f = np.asarray(mesh.triangles)
    if len(f):
        clusters, counts, areas = mesh.cluster_connected_triangles()
        counts = np.asarray(counts)
        areas = np.asarray(areas)
        comps = int(len(counts))
        largest = int(counts.max()) if len(counts) else 0
    else:
        comps = 0
        largest = 0
    return {
        "vertices": int(len(v)),
        "triangles": int(len(f)),
        "connected_triangle_components": comps,
        "largest_component_triangles": largest,
        "surface_area": float(mesh.get_surface_area()) if len(f) else 0.0,
    }


def postprocess_keep_components(mesh, keep: int):
    out = copy.deepcopy(mesh)
    if len(out.triangles) == 0:
        return out
    clusters, counts, _ = out.cluster_connected_triangles()
    clusters = np.asarray(clusters)
    counts = np.asarray(counts)
    if len(counts) <= keep:
        out.remove_unreferenced_vertices()
        return out
    keep_ids = np.argsort(counts)[::-1][:keep]
    remove = ~np.isin(clusters, keep_ids)
    out.remove_triangles_by_mask(remove.tolist())
    out.remove_unreferenced_vertices()
    out.remove_degenerate_triangles()
    out.remove_duplicated_triangles()
    out.remove_duplicated_vertices()
    return out


def fuse_tsdf(output: Path, scene, params: dict, keep_components: int):
    import open3d as o3d

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=float(params["voxel_size"]),
        sdf_trunc=float(params["sdf_trunc"]),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for vid in TRAIN_IDS:
        p = output / "depth" / f"view_{vid:02d}.npz"
        if not p.is_file():
            raise FileNotFoundError(p)
        z = np.load(p)
        depth = np.asarray(z["depth"], dtype=np.float32)
        rgb = np.asarray(np.clip(z["rgb"], 0.0, 1.0) * 255.0, dtype=np.uint8)
        if depth.shape != (scene.views[vid].H, scene.views[vid].W):
            raise RuntimeError(f"Depth shape mismatch in {p}")
        color_o3d = o3d.geometry.Image(np.ascontiguousarray(rgb))
        depth_o3d = o3d.geometry.Image(np.ascontiguousarray(depth))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d,
            depth_o3d,
            depth_scale=1.0,
            depth_trunc=float(params["depth_trunc"]),
            convert_rgb_to_intensity=False,
        )
        volume.integrate(
            rgbd,
            intrinsic=o3d_intrinsic(scene.views[vid]),
            extrinsic=o3d_extrinsic(scene.views[vid]),
        )

    raw = volume.extract_triangle_mesh()
    raw.compute_vertex_normals()
    raw_path = output / "mesh_raw.ply"
    if not o3d.io.write_triangle_mesh(str(raw_path), raw, write_ascii=False, compressed=False):
        raise RuntimeError(f"Failed to write {raw_path}")

    post = postprocess_keep_components(raw, keep_components)
    post.compute_vertex_normals()
    post_path = output / f"mesh_post{keep_components}.ply"
    if not o3d.io.write_triangle_mesh(str(post_path), post, write_ascii=False, compressed=False):
        raise RuntimeError(f"Failed to write {post_path}")

    return {
        "raw_path": str(raw_path),
        "post_path": str(post_path),
        "raw_sha256": sha256_file(raw_path),
        "post_sha256": sha256_file(post_path),
        "raw_stats": mesh_stats(raw),
        "post_stats": mesh_stats(post),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, required=True)
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--project", type=Path, default=Path("/workspace/gaugelock_gs_scan24"))
    ap.add_argument("--legacy", type=Path, default=Path("/workspace/gaugelock_exp3_matched_2dgs_v1"))
    ap.add_argument("--repo", type=Path, default=Path("/workspace/external/2d-gaussian-splatting-exp3"))
    ap.add_argument("--mesh-res", type=int, default=1024)
    ap.add_argument("--keep-components", type=int, default=50)
    ap.add_argument("--run", type=Path, help="Explicit GaugeLock run; overrides historical lookup")
    ap.add_argument("--anchors", type=Path)
    ap.add_argument("--prepared-scan", type=Path)
    ap.add_argument("--cache", type=Path)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("STOP: CUDA is required for depth rendering")
    if args.scan not in [24, 37, 40, 55, 63, 65, 69]:
        raise SystemExit("STOP: unsupported scan")
    if args.mesh_res != 1024:
        raise SystemExit("STOP: frozen protocol requires mesh_res=1024")
    if args.keep_components != 50:
        raise SystemExit("STOP: frozen protocol requires keep_components=50")

    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        rr = out / "EXTRACTION.json"
        if rr.is_file():
            old = json.loads(rr.read_text())
            if old.get("status") == "complete":
                print(f"{args.scan} {args.method}: already complete")
                return
        raise SystemExit(f"STOP: refusing to overwrite partial output {out}")
    out.mkdir(parents=True, exist_ok=True)

    if args.method == "matched_2dgs":
        if any((args.run, args.anchors, args.prepared_scan, args.cache)):
            raise SystemExit("STOP: explicit GaugeLock paths do not apply to matched_2dgs")
        src = render_2dgs(args.scan, out, args.project, args.legacy, args.repo, args.mesh_res)
    else:
        src = render_gaugelock(args.scan, args.method, out, args.project, args.mesh_res,
                               args.run, args.anchors, args.prepared_scan, args.cache)

    scene = src.pop("scene")
    params = src["tsdf"]
    mesh = fuse_tsdf(out, scene, params, args.keep_components)

    result = {
        "schema": "gaugelock.common_mesh_eval.extraction.v1",
        "status": "complete",
        "scan": args.scan,
        "method": args.method,
        "protocol": {
            "depth_kind": "median",
            "depth_ratio_for_2dgs": 1.0,
            "views": TRAIN_IDS,
            "heldout_views_used": [],
            "downscale": 2,
            "background_mask": "training_object_mask_only",
            "rendered_alpha_threshold": None,
            "mesh_res": 1024,
            "depth_scale": 1.0,
            "postprocess_keep_components": 50,
            "tsdf_scale_source": "train_camera_poses_only",
        },
        "source": src,
        "mesh": mesh,
    }
    (out / "EXTRACTION.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")
    print(json.dumps(result, indent=2, allow_nan=True))
    print(f"COMMON MESH EXTRACTION scan{args.scan} {args.method}: COMPLETE")


if __name__ == "__main__":
    main()
