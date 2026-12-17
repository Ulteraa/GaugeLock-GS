#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from gaugelock.utils import atomic_write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k1", type=Path, required=True)
    ap.add_argument("--k2", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    r1 = json.loads((args.k1 / "RUN_RESULT.json").read_text())
    r2 = json.loads((args.k2 / "RUN_RESULT.json").read_text())
    if r1["anchors"]["sha256_before"] != r2["anchors"]["sha256_before"]:
        raise RuntimeError("K=1 and K=2 did not use the same frozen anchors")
    comparison = {
        "schema": "gaugelock.scan24.k1_k2_comparison.v1",
        "anchor_sha256": r1["anchors"]["sha256_before"],
        "anchors": r1["anchors"]["count"],
        "k1": r1["final"],
        "k2": r2["final"],
        "k2_minus_k1": {
            key: r2["final"].get(key, float("nan")) - r1["final"].get(key, float("nan"))
            for key in ("psnr", "foreground_psnr", "ssim", "alpha_iou")
        },
        "geometry_preserved": bool(
            r1["checks"]["anchor_file_bitwise_preserved"]
            and r2["checks"]["anchor_file_bitwise_preserved"]
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output / "COMPARISON.json", comparison)

    p1 = Image.open(r1["outputs"]["contact_sheet"]).convert("RGB")
    p2 = Image.open(r2["outputs"]["contact_sheet"]).convert("RGB")
    width = max(p1.width, p2.width)
    canvas = Image.new("RGB", (2 * width, max(p1.height, p2.height) + 40), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), "Frozen K=1", fill="black")
    draw.text((width + 8, 10), "Frozen K=2", fill="black")
    canvas.paste(p1, (0, 40))
    canvas.paste(p2, (width, 40))
    canvas.save(args.output / "K1_K2_CONTACT_SHEET.png")
    print(json.dumps(comparison, indent=2))
    print("GAUGELOCK K1/K2 COMPARISON: COMPLETE")


if __name__ == "__main__":
    main()
