#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


METRIC_KEYS = [
    "psnr",
    "foreground_psnr",
    "ssim",
    "alpha_iou",
    "alpha_precision",
    "alpha_recall",
    "alpha_mean",
]


def load(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def delta(a: dict, b: dict) -> dict:
    return {k: float(a[k]) - float(b[k]) for k in METRIC_KEYS if k in a and k in b}


def nearly_zero(d: dict, tol: float = 2e-4) -> bool:
    return all(abs(float(v)) <= tol for v in d.values())


def add_panel(canvas: Image.Image, y: int, label: str, image_path: Path, width: int) -> int:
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


def make_comparison_sheet(output: Path, frozen_path: Path, k2_path: Path, center_rows: list[dict]) -> Path | None:
    panels: list[tuple[str, Path]] = [
        ("Frozen K=1, 1500-step lineage", frozen_path / "metrics" / "final_contact_sheet.png"),
        ("Frozen K=2, 1500-step lineage", k2_path / "metrics" / "final_contact_sheet.png"),
    ]
    for row in center_rows:
        p = Path(row["path"]) / "metrics" / "final_contact_sheet.png"
        panels.append((f"Free centers, lr={row['center_lr']:g}", p))
    panels = [(label, path) for label, path in panels if path.is_file()]
    if not panels:
        return None
    opened = [Image.open(path).convert("RGB") for _, path in panels]
    width = max(im.width for im in opened)
    total_h = sum(round(im.height * width / im.width) + 42 for im in opened)
    canvas = Image.new("RGB", (width, total_h), "white")
    y = 0
    for label, path in panels:
        y = add_panel(canvas, y, label, path, width)
    out = output / "CENTER_FREEDOM_CONTACT_SHEET.png"
    canvas.save(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare frozen and free-center GaugeLock controls")
    ap.add_argument("--branch-k1", type=Path, required=True, help="Common frozen K=1 branch checkpoint/run, normally 600 total steps")
    ap.add_argument("--frozen-k1", type=Path, required=True, help="Frozen K=1 endpoint, normally 1500 total steps")
    ap.add_argument("--k2", type=Path, required=True, help="Frozen K=2 endpoint for context")
    ap.add_argument("--center-run", type=Path, action="append", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    branch = load(args.branch_k1 / "RUN_RESULT.json")
    frozen = load(args.frozen_k1 / "RUN_RESULT.json")
    k2 = load(args.k2 / "RUN_RESULT.json")
    common_hash = branch["anchors"]["sha256_after"]
    for name, result in (("frozen", frozen), ("k2", k2)):
        if result["anchors"]["sha256_after"] != common_hash:
            raise RuntimeError(f"Anchor hash mismatch for {name}")

    frozen_initial_delta = delta(frozen["initial"], branch["final"])
    if not nearly_zero(frozen_initial_delta):
        raise RuntimeError(f"Frozen endpoint did not branch from the declared K=1 checkpoint: {frozen_initial_delta}")

    source_step = int(frozen["training_budget"]["source_step"])
    frozen_additional = int(frozen["training_budget"]["additional_steps"])
    frozen_total = int(frozen["training_budget"]["total_step"])

    center_rows: list[dict] = []
    for path in args.center_run:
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
        p95 = float(disp["euclidean_mm"]["p95"])
        median = float(disp["euclidean_mm"]["median"])
        psnr_gain = float(final_delta["psnr"])
        row = {
            "path": str(path),
            "center_lr": float(r["options"]["center_lr"]),
            "initial_minus_branch": initial_delta,
            "final": r["final"],
            "minus_frozen_k1": final_delta,
            "displacement_euclidean_mm": disp["euclidean_mm"],
            "normal_abs_mm": disp["normal_abs_mm"],
            "tangent_mm": disp["tangent_mm"],
            "relative_to_local_spacing": disp["relative_to_local_spacing"],
            "fraction_gt_0_10mm": float(disp["fraction_gt_0_10mm"]),
            "fraction_gt_0_25mm": float(disp["fraction_gt_0_25mm"]),
            "fraction_gt_0_50mm": float(disp["fraction_gt_0_50mm"]),
            "fraction_gt_1_00_spacing": float(disp["fraction_gt_1_00_spacing"]),
            "psnr_gain_per_0_1mm_median": None if median <= 0 else psnr_gain / (median / 0.1),
            "psnr_gain_per_0_1mm_p95": None if p95 <= 0 else psnr_gain / (p95 / 0.1),
        }
        center_rows.append(row)

    center_rows.sort(key=lambda x: x["center_lr"])
    best_psnr = max(center_rows, key=lambda x: x["final"]["psnr"])
    least_drift = min(center_rows, key=lambda x: x["displacement_euclidean_mm"]["p95"])

    args.output.mkdir(parents=True, exist_ok=True)
    sheet = make_comparison_sheet(args.output, args.frozen_k1, args.k2, center_rows)

    result = {
        "schema": "gaugelock.scan24.center_freedom_1500_sweep.v2",
        "status": "complete",
        "experiment_kind": "late_unlock_from_common_600_step_frozen_k1_branch",
        "anchor_sha256": common_hash,
        "anchors": int(branch["anchors"]["count"]),
        "common_branch": {
            "path": str(args.branch_k1),
            "final": branch["final"],
            "source_step": source_step,
        },
        "equal_budget": {
            "additional_steps_each": frozen_additional,
            "total_lineage_steps": frozen_total,
            "seed_sequence_matches": True,
            "fresh_optimizer_for_every_branch": True,
        },
        "frozen_k1": frozen["final"],
        "k2_context": k2["final"],
        "k2_minus_frozen_k1": delta(k2["final"], frozen["final"]),
        "free_center_runs": center_rows,
        "best_free_center_by_psnr": {
            "path": best_psnr["path"],
            "center_lr": best_psnr["center_lr"],
            "final": best_psnr["final"],
            "minus_frozen_k1": best_psnr["minus_frozen_k1"],
            "displacement_euclidean_mm": best_psnr["displacement_euclidean_mm"],
            "relative_to_local_spacing": best_psnr["relative_to_local_spacing"],
        },
        "least_drift_free_center": {
            "path": least_drift["path"],
            "center_lr": least_drift["center_lr"],
            "minus_frozen_k1": least_drift["minus_frozen_k1"],
            "displacement_euclidean_mm": least_drift["displacement_euclidean_mm"],
        },
        "contact_sheet": str(sheet) if sheet else None,
        "interpretation_rule": (
            "Center freedom is useful only if a held-out rendering gain is large enough to justify the measured displacement from the independently reconstructed MVS anchors."
        ),
    }
    out = args.output / "CENTER_FREEDOM_1500_SWEEP.json"
    out.write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# GaugeLock-GS center-freedom audit",
        "",
        f"Frozen K=1 PSNR: {float(frozen['final']['psnr']):.6f}",
        f"Frozen K=2 PSNR: {float(k2['final']['psnr']):.6f}",
        "",
        "| center lr | PSNR | delta PSNR | median drift mm | p95 drift mm | p95 drift / spacing |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in center_rows:
        lines.append(
            "| {lr:.6g} | {p:.6f} | {dp:+.6f} | {med:.6f} | {p95:.6f} | {rel:.6f} |".format(
                lr=row["center_lr"],
                p=float(row["final"]["psnr"]),
                dp=float(row["minus_frozen_k1"]["psnr"]),
                med=float(row["displacement_euclidean_mm"]["median"]),
                p95=float(row["displacement_euclidean_mm"]["p95"]),
                rel=float(row["relative_to_local_spacing"]["p95"]),
            )
        )
    (args.output / "CENTER_FREEDOM_1500_SUMMARY.md").write_text("\n".join(lines) + "\n")

    print(json.dumps(result, indent=2))
    print(f"GAUGELOCK CENTER-FREEDOM 1500 SWEEP: {out}")


if __name__ == "__main__":
    main()
