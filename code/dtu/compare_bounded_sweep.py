#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

METRIC_KEYS = [
    "psnr", "foreground_psnr", "ssim", "alpha_iou", "alpha_precision", "alpha_recall", "alpha_mean",
]

def load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)

def delta(a: dict, b: dict) -> dict:
    return {k: float(a[k]) - float(b[k]) for k in METRIC_KEYS if k in a and k in b}

def nearly_zero(d: dict, tol: float = 2e-4) -> bool:
    return all(abs(float(v)) <= tol for v in d.values())

def fmt_radius(r: float) -> str:
    return "∞" if math.isinf(r) else f"{r:g} mm"

def panel(canvas: Image.Image, y: int, label: str, image_path: Path, width: int) -> int:
    img = Image.open(image_path).convert("RGB")
    if img.width != width:
        h = round(img.height * width / img.width)
        img = img.resize((width, h), Image.Resampling.LANCZOS)
    header_h = 42
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, y, width, y + header_h), fill=(255, 255, 255))
    draw.text((12, y + 10), label, fill=(0, 0, 0), font=ImageFont.load_default())
    canvas.paste(img, (0, y + header_h))
    return y + header_h + img.height

def make_sheet(output: Path, frozen_path: Path, rows: list[dict]) -> Path | None:
    panels = [("Frozen K=1 (ρ = 0)", frozen_path / "metrics" / "final_contact_sheet.png")]
    for row in rows:
        p = Path(row["path"]) / "metrics" / "final_contact_sheet.png"
        panels.append((f"Bounded centers, ρ={fmt_radius(row['radius_mm'])}", p))
    panels = [(label, p) for label, p in panels if p.is_file()]
    if not panels:
        return None
    opened = [Image.open(p).convert("RGB") for _, p in panels]
    width = max(im.width for im in opened)
    total_h = sum(round(im.height * width / im.width) + 42 for im in opened)
    canvas = Image.new("RGB", (width, total_h), "white")
    y = 0
    for label, p in panels:
        y = panel(canvas, y, label, p, width)
    out = output / "BOUNDED_CENTER_CONTACT_SHEET.png"
    canvas.save(out)
    return out

def main() -> None:
    ap = argparse.ArgumentParser(description="Compare GaugeLock bounded-center runs")
    ap.add_argument("--branch-k1", type=Path, required=True)
    ap.add_argument("--frozen-k1", type=Path, required=True)
    ap.add_argument("--bounded-run", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    branch = load(args.branch_k1 / "RUN_RESULT.json")
    frozen = load(args.frozen_k1 / "RUN_RESULT.json")
    common_hash = branch["anchors"]["sha256_after"]
    if frozen["anchors"]["sha256_after"] != common_hash:
        raise RuntimeError("Frozen K=1 hash mismatch")
    source_step = int(frozen["training_budget"]["source_step"])
    frozen_additional = int(frozen["training_budget"]["additional_steps"])
    frozen_total = int(frozen["training_budget"]["total_step"])
    frozen_initial_delta = delta(frozen["initial"], branch["final"])
    if not nearly_zero(frozen_initial_delta):
        raise RuntimeError(f"Frozen endpoint did not branch from declared K=1 checkpoint: {frozen_initial_delta}")

    rows = []
    for path in args.bounded_run:
        r = load(path / "RUN_RESULT.json")
        if r["anchors"]["sha256_after"] != common_hash:
            raise RuntimeError(f"Anchor hash mismatch: {path}")
        if int(r["training_budget"]["source_step"]) != source_step:
            raise RuntimeError(f"Different source step: {path}")
        if int(r["training_budget"]["additional_steps"]) != frozen_additional:
            raise RuntimeError(f"Unequal additional budget: {path}")
        if int(r["training_budget"]["total_step"]) != frozen_total:
            raise RuntimeError(f"Unequal total lineage: {path}")
        initial_delta = delta(r["initial"], branch["final"])
        if not nearly_zero(initial_delta):
            raise RuntimeError(f"Common checkpoint reproduction failed for {path}: {initial_delta}")
        final_delta = delta(r["final"], frozen["final"])
        disp = r["center_displacement"]
        row = {
            "path": str(path),
            "radius_mm": float(r["constraint"]["radius_mm"]),
            "center_lr": float(r["options"]["center_lr"]),
            "final": r["final"],
            "minus_frozen_k1": final_delta,
            "constraint": r["constraint"],
            "displacement_euclidean_mm": disp["euclidean_mm"],
            "relative_to_local_spacing": disp["relative_to_local_spacing"],
            "fraction_gt_0_10mm": float(disp["fraction_gt_0_10mm"]),
            "fraction_gt_0_25mm": float(disp["fraction_gt_0_25mm"]),
            "fraction_gt_0_50mm": float(disp["fraction_gt_0_50mm"]),
        }
        rows.append(row)
    rows.sort(key=lambda x: (math.isinf(x["radius_mm"]), x["radius_mm"]))
    args.output.mkdir(parents=True, exist_ok=True)
    best = max(rows, key=lambda x: x["final"]["psnr"])
    sheet = make_sheet(args.output, args.frozen_k1, rows)
    result = {
        "schema": "gaugelock.scan24.bounded_center_frontier.v1",
        "status": "complete",
        "experiment_kind": "late_unlock_hard_bounded_center_from_common_600_step_k1_branch",
        "anchor_sha256": common_hash,
        "anchors": int(branch["anchors"]["count"]),
        "common_branch": {"path": str(args.branch_k1), "final": branch["final"], "source_step": source_step},
        "equal_budget": {"additional_steps_each": frozen_additional, "total_lineage_steps": frozen_total, "seed_sequence_matches": True},
        "frozen_k1": frozen["final"],
        "bounded_runs": rows,
        "best_bounded_by_psnr": best,
        "contact_sheet": str(sheet) if sheet else None,
    }
    out = args.output / "BOUNDED_CENTER_SWEEP.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        "# GaugeLock-GS bounded-center frontier",
        "",
        f"Frozen K=1 PSNR: {float(frozen['final']['psnr']):.6f}",
        "",
        "| radius mm | PSNR | delta PSNR | median drift mm | p95 drift mm | DTU overall |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        rtxt = "inf" if math.isinf(row["radius_mm"]) else f"{row['radius_mm']:.4f}"
        lines.append(
            "| {r} | {p:.6f} | {dp:+.6f} | {med:.6f} | {p95:.6f} | ... |".format(
                r=rtxt,
                p=float(row["final"]["psnr"]),
                dp=float(row["minus_frozen_k1"]["psnr"]),
                med=float(row["displacement_euclidean_mm"]["median"]),
                p95=float(row["displacement_euclidean_mm"]["p95"]),
            )
        )
    (args.output / "BOUNDED_CENTER_SUMMARY.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(result, indent=2))
    print(f"GAUGELOCK BOUNDED-CENTER SWEEP: {out}")

if __name__ == "__main__":
    main()
