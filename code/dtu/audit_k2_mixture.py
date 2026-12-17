#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import torch


def dist(x: np.ndarray, percentiles=(5, 25, 50, 75, 90, 95, 99)) -> dict:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    out = {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()), "max": float(x.max())}
    out.update({f"p{p}": float(np.percentile(x, p)) for p in percentiles})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if int(ckpt.get("components", -1)) != 2:
        raise RuntimeError("Checkpoint is not K=2")
    state = ckpt["model"]
    logits = state["mix_logits"].float().numpy()
    logits = logits - logits.max(axis=1, keepdims=True)
    w = np.exp(logits)
    w /= w.sum(axis=1, keepdims=True)
    dominant = w.max(axis=1)
    entropy = -(w * np.log(np.maximum(w, 1e-12))).sum(axis=1) / math.log(2.0)

    scale = state["log_scale_delta"].float().numpy()
    scale_delta = np.linalg.norm(scale[:, 0] - scale[:, 1], axis=1)
    angle = state["angle"].float().numpy()
    delta = np.mod(np.abs(angle[:, 0] - angle[:, 1]), math.pi)
    delta = np.minimum(delta, math.pi - delta) * (180.0 / math.pi)
    sh = state["sh_coeffs"].float().numpy()
    sh_delta = np.linalg.norm((sh[:, 0] - sh[:, 1]).reshape(len(sh), -1), axis=1)
    dc_delta = np.linalg.norm(sh[:, 0, 0] - sh[:, 1, 0], axis=1)
    alpha = torch.sigmoid(state["total_opacity_logit"].float()).numpy().reshape(-1)

    result = {
        "schema": "gaugelock.k2_mixture_audit.v1",
        "status": "complete",
        "checkpoint": str(args.checkpoint),
        "step": int(ckpt.get("step", -1)),
        "anchors": int(ckpt.get("num_anchors", len(w))),
        "mixture": {
            "dominant_weight": dist(dominant),
            "normalized_entropy_bits": dist(entropy),
            "fraction_dominant_ge_0_60": float(np.mean(dominant >= 0.60)),
            "fraction_dominant_ge_0_75": float(np.mean(dominant >= 0.75)),
            "fraction_dominant_ge_0_90": float(np.mean(dominant >= 0.90)),
            "component_0_weight_mean": float(w[:, 0].mean()),
            "component_1_weight_mean": float(w[:, 1].mean()),
        },
        "component_differentiation": {
            "log_scale_l2_difference": dist(scale_delta),
            "inplane_angle_separation_degrees": dist(delta),
            "all_sh_l2_difference": dist(sh_delta),
            "dc_rgb_l2_difference": dist(dc_delta),
        },
        "total_anchor_alpha": dist(alpha),
        "nondegenerate": bool(
            np.median(scale_delta) > 1e-3
            or np.median(sh_delta) > 1e-3
            or np.mean(dominant >= 0.60) > 0.01
        ),
        "note": (
            "A K=2 quality gain is meaningful only together with the equal-budget K=1 control; "
            "this audit checks whether the two co-located components actually differentiate."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"GAUGELOCK K2 MIXTURE AUDIT: {args.output}")

if __name__ == "__main__":
    main()
