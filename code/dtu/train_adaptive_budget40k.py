#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from gaugelock.camera import to_raster_camera
from gaugelock.data import HELDOUT_IDS, TRAIN_IDS, compose_target, load_scene
from gaugelock.metrics import evaluate, make_contact_sheet, ssim_value
from gaugelock.model import load_anchor_arrays
from gaugelock.adaptive import AdaptiveBoundedAnchorControl
from gaugelock.precompute import build_visibility_cache, compute_base_quaternion, compute_base_scale
from gaugelock.renderer import FrozenSurfelRasterizer
from gaugelock.utils import atomic_write_json, distribution, set_seed, sha256_file
from train_frozen_mixture import (
    EXPECTED_ANCHOR_COUNT,
    EXPECTED_ANCHOR_SHA,
    append_jsonl,
    gradient_norm,
    materialize_optimizer_state,
    maybe_lpips,
)

EXPECTED_BUDGET_SHA = "16ae912a6983da96f74d6523b8a10a891bea10a88b3574ba8ace08069a216746"


def _parse_step_set(text: str) -> set[int]:
    return {int(x.strip()) for x in str(text).split(",") if x.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description="GaugeLock-GS strict 40K per-anchor hard-budget experiment")
    ap.add_argument("--anchors", type=Path, default=Path("/workspace/monomvsnet_scan24_train42_n9/anchors_frozen.npz"))
    ap.add_argument("--prepared-scan", type=Path, default=Path("/workspace/data/MonoMVSNet/dtu_test_train42/scan24"))
    ap.add_argument("--budget-npz", type=Path, default=Path("/workspace/gaugelock_adaptive_metadata_scan24_exact_v2/adaptive_budgets_exact_v2.npz"))
    ap.add_argument("--budget-key", choices=["rho_adaptive_mm","rho_shuffled_mm"], required=True)
    ap.add_argument("--variant", choices=["adaptive","shuffled"], required=True)
    ap.add_argument("--expected-budget-sha", default=EXPECTED_BUDGET_SHA)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--milestone-steps", type=str, default="5000,10000,20000,30000,40000")
    ap.add_argument("--geometry-snapshot-steps", type=str, default="20000,40000")
    ap.add_argument("--audit-sample-size", type=int, default=200000)
    ap.add_argument("--alpha-init", type=float, default=0.03)
    ap.add_argument("--scale-multiplier", type=float, default=1.0)
    ap.add_argument("--sh-degree", type=int, choices=[0,1,2,3], default=1)
    ap.add_argument("--frustum-margin", type=float, default=0.08)
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/gaugelock_scan24_cache"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--expected-anchor-sha", default=EXPECTED_ANCHOR_SHA)
    ap.add_argument("--expected-anchor-count", type=int, default=EXPECTED_ANCHOR_COUNT)
    ap.add_argument("--color-lr", type=float, default=0.01)
    ap.add_argument("--opacity-lr", type=float, default=0.01)
    ap.add_argument("--scale-lr", type=float, default=0.002)
    ap.add_argument("--angle-lr", type=float, default=0.002)
    ap.add_argument("--center-lr", type=float, default=0.004)
    ap.add_argument("--lambda-dssim", type=float, default=0.2)
    ap.add_argument("--lambda-scale", type=float, default=1e-5)
    ap.add_argument("--lambda-angle", type=float, default=0.0)
    ap.add_argument("--lambda-center", type=float, default=0.0)
    ap.add_argument("--lpips", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("STOP: CUDA is required")
    if args.steps != 40000:
        raise SystemExit("STOP: adaptive experiment is fixed at exactly 40000 steps")
    if args.center_lr <= 0:
        raise SystemExit("STOP: --center-lr must be positive")
    expected_key = "rho_adaptive_mm" if args.variant == "adaptive" else "rho_shuffled_mm"
    if args.budget_key != expected_key:
        raise SystemExit(f"STOP: variant={args.variant} requires --budget-key {expected_key}")

    milestone_steps = _parse_step_set(args.milestone_steps)
    snapshot_steps = _parse_step_set(args.geometry_snapshot_steps)
    if any(s <= 0 or s > args.steps for s in milestone_steps | snapshot_steps):
        raise SystemExit("STOP: milestone/snapshot steps must lie in [1,40000]")

    device = torch.device("cuda")
    set_seed(args.seed)

    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise SystemExit(f"STOP: refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    for d in ["metrics","checkpoints","geometry_snapshots"]:
        (output/d).mkdir(exist_ok=True)

    anchor_sha_before = sha256_file(args.anchors)
    if args.expected_anchor_sha and anchor_sha_before != args.expected_anchor_sha:
        raise RuntimeError("Anchor SHA mismatch")
    arrays = load_anchor_arrays(args.anchors)
    if args.expected_anchor_count and len(arrays.xyz) != args.expected_anchor_count:
        raise RuntimeError("Anchor count mismatch")

    budget_sha = sha256_file(args.budget_npz)
    if args.expected_budget_sha and budget_sha != args.expected_budget_sha:
        raise RuntimeError(f"Budget SHA mismatch: {budget_sha}")
    bz = np.load(args.budget_npz, allow_pickle=False)
    if args.budget_key not in bz.files:
        raise RuntimeError(f"Missing budget key {args.budget_key}")
    rho_np = np.asarray(bz[args.budget_key], dtype=np.float32)
    if rho_np.shape != (len(arrays.xyz),):
        raise RuntimeError(f"Budget shape mismatch: {rho_np.shape}")
    if not np.isfinite(rho_np).all() or np.any(rho_np < 0):
        raise RuntimeError("Budget has invalid values")
    budget_anchor_sha = str(np.asarray(bz["anchor_sha256"]).item())
    if budget_anchor_sha != anchor_sha_before:
        raise RuntimeError("Budget/anchor provenance SHA mismatch")
    budget_mean = float(rho_np.mean())
    if abs(budget_mean - 0.10) > 1e-6:
        raise RuntimeError(f"Mean nominal budget is not 0.10 mm: {budget_mean}")

    # Exact shuffled-control invariant: same radius multiset.
    if "rho_adaptive_mm" in bz.files and "rho_shuffled_mm" in bz.files:
        ra=np.asarray(bz["rho_adaptive_mm"],np.float32)
        rs=np.asarray(bz["rho_shuffled_mm"],np.float32)
        if not np.array_equal(np.sort(ra),np.sort(rs)):
            raise RuntimeError("Adaptive/shuffled radius multisets differ")
    uncertainty = np.asarray(bz["uncertainty"], dtype=np.float32)
    mean_view_conf = np.asarray(bz["mean_view_confidence"], dtype=np.float32)
    var_view_conf = np.asarray(bz["variance_view_confidence"], dtype=np.float32)
    distinct_views = np.asarray(bz["distinct_reference_views"], dtype=np.int16)

    scene = load_scene(args.prepared_scan, downscale=args.downscale)
    if scene.train_ids != TRAIN_IDS or scene.test_ids != HELDOUT_IDS:
        raise RuntimeError("Unexpected 42/7 split")
    cameras = {view_id: to_raster_camera(scene.views[view_id], device) for view_id in range(49)}

    xyz_for_scale = torch.from_numpy(arrays.xyz).to(device=device)
    geometry_tag = f"{anchor_sha_before[:12]}_n{len(arrays.xyz)}"
    cache_tag = f"{geometry_tag}_ds{args.downscale}"
    base_scale = compute_base_scale(xyz_for_scale, args.cache_dir / f"base_scale_{geometry_tag}.npy")
    print(json.dumps({"stage":"base_scale",**distribution(base_scale)}), flush=True)
    normals_for_frame = torch.from_numpy(arrays.normal).to(device=device,dtype=torch.float32)
    base_quaternion = compute_base_quaternion(normals_for_frame, args.cache_dir / f"base_quaternion_{geometry_tag}.npy")
    del normals_for_frame
    visibility_cpu, visibility_report = build_visibility_cache(
        scene, xyz_for_scale, cameras,
        args.cache_dir / f"visibility_{cache_tag}_m{args.frustum_margin:.3f}.pt",
        margin=args.frustum_margin,
    )
    del xyz_for_scale
    torch.cuda.empty_cache()

    model = AdaptiveBoundedAnchorControl(
        arrays, base_scale, components=1, alpha_init=args.alpha_init,
        scale_multiplier=args.scale_multiplier, sh_degree=args.sh_degree,
        base_quaternion=base_quaternion, device=device,
        radius_per_anchor_mm=rho_np,
    )
    del base_scale, base_quaternion
    if torch.count_nonzero(model.xyz_delta).item() != 0:
        raise RuntimeError("Center offsets must initialize at zero")
    model.project_center_offsets()
    budget_summary = model.budget_summary()

    optimizer = model.optimizer(
        color_lr=args.color_lr, opacity_lr=args.opacity_lr,
        scale_lr=args.scale_lr, angle_lr=args.angle_lr, center_lr=args.center_lr,
    )
    rasterizer = FrozenSurfelRasterizer(background=(1.,1.,1.), allow_trainable_centers=True)
    lpips_model = maybe_lpips(args.lpips, device)
    visibility = {vid: ids.long().pin_memory() for vid,ids in visibility_cpu.items()}
    del visibility_cpu

    print(json.dumps({
        "stage":"budget","variant":args.variant,"budget_key":args.budget_key,
        "budget_sha256":budget_sha,"budget":budget_summary
    }), flush=True)

    initial_dir=output/"metrics"/"initial_test"
    initial=evaluate(scene,model,rasterizer,cameras,visibility,scene.test_ids,initial_dir,lpips_model=None,save_images=True)
    atomic_write_json(output/"metrics"/"initial.json",initial)
    make_contact_sheet(initial_dir,scene.test_ids,output/"metrics"/"initial_contact_sheet.png",
                       title=f"GaugeLock {args.variant} per-anchor budget: initial")
    print(json.dumps({"stage":"initial","variant":args.variant,**initial["aggregate"]}),flush=True)

    materialize_optimizer_state(optimizer)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    trace_path=output/"metrics"/"training.jsonl"
    trace_path.unlink(missing_ok=True)
    milestone_records=[]
    rng=np.random.default_rng(args.seed)
    train_ids=np.asarray(scene.train_ids,dtype=np.int64)
    first_gradient=None
    first_center_gradient=None
    start_time=time.time()

    model.train()
    bar=trange(1,args.steps+1,desc=f"GaugeLock {args.variant} rho_i")
    for step in bar:
        view_id=int(rng.choice(train_ids))
        ids=visibility[view_id].to(device=device,dtype=torch.long,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        components=model.component_tensors(ids)
        out=rasterizer(components,cameras[view_id])
        pred=out["rgb"]
        target,mask=compose_target(scene.views[view_id],device)

        l1=(pred-target).abs().mean()
        dssim=1.0-ssim_value(pred.clamp(0,1),target)
        alpha_loss=(out["alpha"][0]-mask).abs().mean()  # diagnostic only; lambda_alpha is frozen at zero
        reg=model.regularization(ids,entropy_weight=0.0,scale_weight=args.lambda_scale,angle_weight=args.lambda_angle)
        center_reg=model.xyz_delta.index_select(0,ids).square().sum(dim=-1).mean()
        photo=(1.0-args.lambda_dssim)*l1+args.lambda_dssim*dssim
        loss=photo+reg["total"]+args.lambda_center*center_reg
        loss.backward()

        if model.xyz.grad is not None:
            raise RuntimeError("Immutable anchor buffer received gradients")
        if model.xyz_delta.grad is None:
            raise RuntimeError("Center offsets received no gradients")
        if first_gradient is None:
            first_gradient=gradient_norm(model.parameters())
            first_center_gradient=float(torch.linalg.norm(model.xyz_delta.grad.detach()).cpu())
            if not (first_gradient>0 and first_center_gradient>0):
                raise RuntimeError("Invalid first gradients")
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss")

        optimizer.step()
        model.project_center_offsets()
        optimizer.zero_grad(set_to_none=True)
        row={
            "step":step,"view_id":view_id,"loss":float(loss.detach()),"photo":float(photo.detach()),
            "alpha_loss_diagnostic":float(alpha_loss.detach()),"lambda_alpha":0.0,
            "center_reg":float(center_reg.detach()),"visible_anchors":int(len(ids)),
        }
        if step==1 or step%50==0:
            append_jsonl(trace_path,row)
        bar.set_postfix(loss=f"{row['loss']:.4f}",view=view_id)
        del components,out,pred,target,mask,l1,dssim,alpha_loss,reg,center_reg,photo,loss,ids

        if step in milestone_steps:
            torch.cuda.empty_cache()
            save_images_now=step in {20000,40000}
            interim_dir=output/"metrics"/f"test_{step:06d}"
            interim=evaluate(scene,model,rasterizer,cameras,visibility,scene.test_ids,interim_dir,
                             lpips_model=None,save_images=save_images_now)
            disp=model.displacement_summary()
            util=model.budget_utilization_summary()
            rec={"step":step,"metrics":interim["aggregate"],"center_displacement":disp,"budget_utilization":util}
            milestone_records.append(rec)
            atomic_write_json(output/"metrics"/f"test_{step:06d}.json",rec)
            if save_images_now:
                make_contact_sheet(interim_dir,scene.test_ids,output/"metrics"/f"contact_{step:06d}.png",
                                   title=f"GaugeLock {args.variant} rho_i, step={step}")
            print(json.dumps({
                "stage":"milestone","step":step,"variant":args.variant,
                **interim["aggregate"],
                "center_median_mm":disp["euclidean_mm"]["median"],
                "center_p95_mm":disp["euclidean_mm"]["p95"],
                "budget_util_median":util["median"],
                "saturation_fraction":model.radius_saturation_fraction(),
            }),flush=True)
            model.train()

        if step in snapshot_steps:
            with torch.no_grad():
                delta_np=model.xyz_delta.detach().cpu().numpy().astype(np.float32)
            snap=output/"geometry_snapshots"/f"xyz_delta_{step:06d}.npz"
            np.savez_compressed(
                snap,xyz_delta=delta_np,step=np.asarray(step,np.int64),
                variant=np.asarray(args.variant),budget_key=np.asarray(args.budget_key),
                budget_sha=np.asarray(budget_sha),anchor_sha=np.asarray(anchor_sha_before),
            )
            print(json.dumps({"stage":"geometry_snapshot","step":step,"path":str(snap)}),flush=True)
            del delta_np

    elapsed=time.time()-start_time
    final_dir=output/"metrics"/"final_test"
    final=evaluate(scene,model,rasterizer,cameras,visibility,scene.test_ids,final_dir,
                   lpips_model=lpips_model,save_images=True)
    train_probe=evaluate(scene,model,rasterizer,cameras,visibility,scene.train_ids[::7][:6],
                         output/"metrics"/"final_train_probe",lpips_model=None,save_images=False)
    displacement=model.displacement_summary()
    utilization=model.budget_utilization_summary()

    sample_path=output/"metrics"/"center_displacement_sample.npz"
    sample_size=min(int(args.audit_sample_size),model.num_anchors)
    if sample_size>0:
        sample_rng=np.random.default_rng(args.seed+1729)
        sample_ids_np=np.sort(sample_rng.choice(model.num_anchors,size=sample_size,replace=False).astype(np.int64))
        sample_ids=torch.from_numpy(sample_ids_np).to(device=device,dtype=torch.long)
        with torch.no_grad():
            sample_delta=model.xyz_delta.index_select(0,sample_ids).detach().cpu().numpy().astype(np.float32)
        np.savez_compressed(
            sample_path,
            anchor_id=sample_ids_np,
            xyz_original=arrays.xyz[sample_ids_np].astype(np.float32),
            xyz_moved=(arrays.xyz[sample_ids_np]+sample_delta).astype(np.float32),
            xyz_delta=sample_delta,normal=arrays.normal[sample_ids_np].astype(np.float32),
            original_max_confidence=arrays.confidence[sample_ids_np].astype(np.float32),
            original_max_support=arrays.support[sample_ids_np].astype(np.int16),
            mean_view_confidence=mean_view_conf[sample_ids_np],
            variance_view_confidence=var_view_conf[sample_ids_np],
            distinct_reference_views=distinct_views[sample_ids_np],
            uncertainty=uncertainty[sample_ids_np],
            rho_budget_mm=rho_np[sample_ids_np],
            variant=np.asarray(args.variant),steps=np.asarray(args.steps,np.int64),
        )
        del sample_ids,sample_delta

    atomic_write_json(output/"metrics"/"final.json",final)
    atomic_write_json(output/"metrics"/"final_train_probe.json",train_probe)
    atomic_write_json(output/"metrics"/"center_displacement.json",displacement)
    atomic_write_json(output/"metrics"/"budget_utilization.json",utilization)
    make_contact_sheet(final_dir,scene.test_ids,output/"metrics"/"final_contact_sheet.png",
                       title=f"GaugeLock {args.variant} per-anchor budget, 40K")

    checkpoint_path=output/"checkpoints"/"adaptive_budget40k_final.pt"
    model.save_center_checkpoint(checkpoint_path,step=args.steps,metadata={
        "anchors":str(args.anchors),"anchor_sha256":anchor_sha_before,
        "strict_from_scratch":True,"steps":args.steps,"lambda_alpha":0.0,
        "variant":args.variant,"budget_npz":str(args.budget_npz),"budget_key":args.budget_key,
        "budget_sha256":budget_sha,"mean_nominal_budget_mm":budget_mean,"seed":args.seed,
    })

    anchor_sha_after=sha256_file(args.anchors)
    checks={
        "anchor_file_bitwise_preserved":anchor_sha_after==anchor_sha_before,
        "anchor_count_preserved":model.num_anchors==len(arrays.xyz),
        "immutable_anchor_buffer_requires_grad_false":not model.xyz.requires_grad,
        "center_offsets_require_grad_true":model.xyz_delta.requires_grad,
        "budget_anchor_sha_matches":budget_anchor_sha==anchor_sha_before,
        "budget_sha_matches":budget_sha==args.expected_budget_sha,
        "budget_vector_count_matches":len(rho_np)==model.num_anchors,
        "mean_nominal_budget_exact_0p10mm":abs(budget_mean-.10)<1e-6,
        "heldout_geometry_leakage_empty":True,
        "strict_from_scratch_no_warm_start":True,
        "lambda_alpha_exact_zero":True,
        "exact_40000_steps":args.steps==40000,
        "first_gradient_nonzero":bool(first_gradient and first_gradient>0),
        "first_center_gradient_nonzero":bool(first_center_gradient and first_center_gradient>0),
        "hard_constraint_satisfied":model.max_constraint_violation_mm()<1e-6,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Adaptive invariant failure: {checks}")

    result={
        "schema":"gaugelock.scan24.adaptive_budget40k.v1","status":"complete",
        "experiment_kind":"strict_per_anchor_hard_budget_from_identical_scratch_initialization",
        "variant":args.variant,
        "anchors":{"path":str(args.anchors),"sha256_before":anchor_sha_before,"sha256_after":anchor_sha_after,
                   "count":model.num_anchors,"no_filtering_or_pruning":True},
        "budget":{"path":str(args.budget_npz),"sha256":budget_sha,"key":args.budget_key,
                  "summary_mm":budget_summary,"mean_nominal_budget_mm":budget_mean},
        "split":{"train_views":scene.train_ids,"heldout_views":scene.test_ids,"heldout_used_for_geometry":[]},
        "initial":initial["aggregate"],"final":final["aggregate"],"train_probe":train_probe["aggregate"],
        "constraint":{"kind":"hard_l2_projection_per_anchor_mm",
                      "max_violation_mm":model.max_constraint_violation_mm(),
                      "saturation_fraction":model.radius_saturation_fraction(),
                      "utilization":utilization},
        "center_displacement":displacement,"milestones":milestone_records,
        "geometry_snapshot_steps":sorted(snapshot_steps),
        "training_budget":{"source_step":0,"total_step":args.steps,"strict_from_scratch":True},
        "first_gradient_norm":first_gradient,"first_center_gradient_norm":first_center_gradient,
        "elapsed_seconds":elapsed,"peak_cuda_memory_gib":float(torch.cuda.max_memory_allocated()/1024**3),
        "visibility":visibility_report,"checks":checks,
        "options":{k:(str(v) if isinstance(v,Path) else v) for k,v in vars(args).items()},
        "outputs":{"checkpoint":str(checkpoint_path),"contact_sheet":str(output/"metrics"/"final_contact_sheet.png"),
                   "center_displacement_sample":str(sample_path) if sample_size>0 else None},
    }
    atomic_write_json(output/"RUN_RESULT.json",result)
    print(json.dumps(result,indent=2),flush=True)
    print("GAUGELOCK ADAPTIVE BUDGET 40K BRANCH: COMPLETE",flush=True)


if __name__=="__main__":
    main()
