#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from pathlib import Path


def load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def metric_block(result: dict) -> dict:
    return dict(result["final"])


def subtract(a: dict, b: dict) -> dict:
    keys = ["psnr", "foreground_psnr", "ssim", "alpha_iou", "alpha_precision", "alpha_recall", "alpha_mean"]
    return {k: float(a[k]) - float(b[k]) for k in keys if k in a and k in b}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-k1", type=Path, required=True)
    ap.add_argument("--k1-continued", type=Path, required=True)
    ap.add_argument("--k2", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    base = load(args.base_k1 / "RUN_RESULT.json")
    cont = load(args.k1_continued / "RUN_RESULT.json")
    k2 = load(args.k2 / "RUN_RESULT.json")
    hashes = {
        base["anchors"]["sha256_after"],
        cont["anchors"]["sha256_after"],
        k2["anchors"]["sha256_after"],
    }
    if len(hashes) != 1:
        raise RuntimeError(f"Anchor SHA mismatch across runs: {sorted(hashes)}")
    if int(base["components"]) != 1 or int(cont["components"]) != 1 or int(k2["components"]) != 2:
        raise RuntimeError("Unexpected K values in comparison inputs")

    cont_budget = cont.get("training_budget", {})
    k2_opts = k2.get("options", {})
    k2_steps = int(k2_opts.get("steps", -1))
    cont_steps = int(cont_budget.get("additional_steps", cont.get("options", {}).get("steps", -2)))
    if cont_steps != k2_steps:
        raise RuntimeError(f"Unequal additional budgets: K1={cont_steps}, K2={k2_steps}")

    base_final = metric_block(base)
    cont_initial = dict(cont["initial"])
    reproduction = subtract(cont_initial, base_final)
    # Rendering the same checkpoint should reproduce nearly exactly. Tiny numeric
    # differences are tolerated because evaluation invokes the CUDA rasterizer anew.
    if abs(reproduction.get("psnr", 0.0)) > 1e-3:
        raise RuntimeError(f"K=1 checkpoint reproduction failed: {reproduction}")

    cont_final = metric_block(cont)
    k2_final = metric_block(k2)
    result = {
        "schema": "gaugelock.scan24.equal_budget_comparison.v1",
        "status": "complete",
        "anchor_sha256": next(iter(hashes)),
        "anchors": int(base["anchors"]["count"]),
        "common_start": {
            "base_k1": str(args.base_k1),
            "base_k1_final": base_final,
            "k1_continuation_initial_minus_base": reproduction,
            "k2_initial_minus_base": subtract(dict(k2["initial"]), base_final),
        },
        "additional_steps_each": cont_steps,
        "k1_continued": cont_final,
        "k2_mixture": k2_final,
        "k2_minus_k1_continued": subtract(k2_final, cont_final),
        "geometry_preserved": bool(
            base["checks"]["anchor_file_bitwise_preserved"]
            and cont["checks"]["anchor_file_bitwise_preserved"]
            and k2["checks"]["anchor_file_bitwise_preserved"]
            and base["checks"]["centers_require_grad_false"]
            and cont["checks"]["centers_require_grad_false"]
            and k2["checks"]["centers_require_grad_false"]
        ),
        "interpretation_rule": (
            "K=2 is supported only if its final held-out metrics exceed the K=1 continuation "
            "trained for the same additional steps from the same checkpoint."
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "FAIR_COMPARISON.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(f"GAUGELOCK FAIR COMPARISON: {path}")

if __name__ == "__main__":
    main()
