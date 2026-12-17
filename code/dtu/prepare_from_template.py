#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

HELDOUT = {0, 8, 16, 24, 32, 40, 48}
TRAIN = [i for i in range(49) if i not in HELDOUT]


def read_pair(path: Path):
    lines = [x.strip() for x in path.read_text().splitlines() if x.strip()]
    if not lines:
        raise RuntimeError(f"empty pair file: {path}")
    n = int(lines[0])
    p = 1
    rows = []
    for _ in range(n):
        ref = int(lines[p]); p += 1
        toks = lines[p].split(); p += 1
        m = int(toks[0])
        vals = toks[1:]
        if len(vals) != 2 * m:
            raise RuntimeError(
                f"bad pair row for ref {ref}: expected {2*m} tokens, got {len(vals)}"
            )
        src = [int(vals[2*j]) for j in range(m)]
        score = [float(vals[2*j+1]) for j in range(m)]
        rows.append((ref, src, score))
    return rows


def find_view_file(root: Path, view: int, kind: str) -> Path:
    if kind == "image":
        dnames = ["image", "images"]
        stems = [f"{view:06d}", f"{view:08d}", f"{view:03d}", str(view)]
        exts = [".png", ".jpg", ".jpeg", ".JPG", ".PNG"]
    elif kind == "mask":
        dnames = ["mask", "masks", "object_masks"]
        stems = [f"{view:03d}", f"{view:06d}", f"{view:08d}", str(view)]
        exts = [".png", ".jpg", ".jpeg", ".PNG", ".JPG"]
    else:
        raise ValueError(kind)

    exact = []
    for dn in dnames:
        d = root / dn
        if not d.is_dir():
            continue
        for stem in stems:
            for ext in exts:
                p = d / f"{stem}{ext}"
                if p.is_file() and not p.name.startswith("._"):
                    exact.append(p)

    unique = []
    seen = set()
    for p in exact:
        key = str(p.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(p)

    if len(unique) == 1:
        return unique[0]
    if len(unique) > 1:
        pref_stem = f"{view:06d}" if kind == "image" else f"{view:03d}"
        for p in unique:
            if p.stem == pref_stem:
                return p
        raise RuntimeError(f"ambiguous {kind} files for view {view}: {unique}")

    cands = []
    for dn in dnames:
        d = root / dn
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if (
                not p.is_file()
                or p.name.startswith("._")
                or p.suffix.lower() not in {".png", ".jpg", ".jpeg"}
            ):
                continue
            try:
                if int(p.stem) == view:
                    cands.append(p)
            except ValueError:
                pass
    if len(cands) != 1:
        raise RuntimeError(
            f"expected exactly one {kind} for view {view}; found {cands}"
        )
    return cands[0]


def link_or_copy(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(str(src.resolve()), str(dst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", type=int, required=True)
    ap.add_argument("--raw-scene", type=Path)
    ap.add_argument(
        "--template-prepared",
        type=Path,
        default=Path("/workspace/data/MonoMVSNet/dtu_test_train42/scan24"),
    )
    ap.add_argument(
        "--template-raw",
        type=Path,
        default=Path("/workspace/data/DTU/dtu_scan24"),
    )
    ap.add_argument("--output", type=Path)
    ap.add_argument("--copy-pixels", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    scan = int(a.scan)
    raw = (a.raw_scene or Path(f"/workspace/data/DTU/dtu_scan{scan}")).resolve()
    out = (
        a.output
        or Path(f"/workspace/data/MonoMVSNet/dtu_test_train42/scan{scan}")
    ).resolve()
    template = a.template_prepared.resolve()
    template_raw = a.template_raw.resolve()

    if not raw.is_dir():
        raise SystemExit(f"STOP: raw scene missing: {raw}")
    for req in [
        raw / "cameras.npz",
        template / "pair.txt",
        template / "cams",
        template_raw / "cameras.npz",
    ]:
        if not req.exists():
            raise SystemExit(f"STOP: required input missing: {req}")

    rows = read_pair(template / "pair.txt")
    refs = [r for r, _, _ in rows]
    sources = [s for _, src, _ in rows for s in src]
    if refs != TRAIN:
        raise SystemExit(
            f"STOP: template pair refs are not exact frozen train42 order: {refs}"
        )
    leak = sorted(set(refs + sources) & HELDOUT)
    if leak:
        raise SystemExit(
            f"STOP: held-out IDs occur in pair refs/sources: {leak}"
        )
    if any(s < 0 or s >= 49 for s in sources):
        raise SystemExit("STOP: pair.txt source outside fixed ID range 0..48")
    min_sources = min(len(src) for _, src, _ in rows)
    if min_sources < 8:
        raise SystemExit(
            f"STOP: pair.txt has fewer than 8 sources for a reference: {min_sources}"
        )

    z0 = np.load(template_raw / "cameras.npz", allow_pickle=False)
    zt = np.load(raw / "cameras.npz", allow_pickle=False)
    world_diffs = []
    missing = []
    for i in range(49):
        k = f"world_mat_{i}"
        if k not in z0.files or k not in zt.files:
            missing.append(k)
            continue
        A = np.asarray(z0[k], dtype=np.float64)
        B = np.asarray(zt[k], dtype=np.float64)
        world_diffs.append(float(np.max(np.abs(A - B))))
    if missing:
        raise SystemExit(
            f"STOP: target/template camera archive missing world matrices: {missing}"
        )

    max_world_diff = max(world_diffs) if world_diffs else float("inf")
    if max_world_diff > 1e-6:
        raise SystemExit(
            f"STOP: scan{scan} world matrices differ from audited scan24 "
            f"(max abs {max_world_diff:.3e}); cannot safely reuse common DTU cams/pair."
        )

    scale_diffs = []
    for i in range(49):
        k = f"scale_mat_{i}"
        if k in z0.files and k in zt.files:
            scale_diffs.append(
                float(
                    np.max(
                        np.abs(
                            np.asarray(z0[k], np.float64)
                            - np.asarray(zt[k], np.float64)
                        )
                    )
                )
            )
    max_scale_diff = max(scale_diffs) if scale_diffs else None

    image_sources = [find_view_file(raw, i, "image") for i in range(49)]
    mask_sources = [find_view_file(raw, i, "mask") for i in range(49)]

    cams = sorted((template / "cams").glob("*_cam.txt"))
    if len(cams) < 49:
        raise SystemExit(
            f"STOP: template has only {len(cams)} camera text files"
        )

    if out.exists():
        marker = out / "PREP_RESULT.json"
        if marker.is_file() and not a.force:
            old = json.loads(marker.read_text())
            if old.get("status") == "pass":
                print(json.dumps(old, indent=2))
                print("MULTISCAN MVS INPUT PREP: ALREADY PASS")
                return
        if not a.force:
            raise SystemExit(
                f"STOP: prepared target exists without PASS marker: {out}. "
                "Remove it or use --force after review."
            )
        shutil.rmtree(out)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(
        tempfile.mkdtemp(prefix=f".scan{scan}_prepare.", dir=str(out.parent))
    )

    try:
        (tmp / "images").mkdir()
        (tmp / "object_masks").mkdir()
        (tmp / "cams").mkdir()

        shutil.copy2(template / "pair.txt", tmp / "pair.txt")
        for c in cams:
            shutil.copy2(c, tmp / "cams" / c.name)

        for i, (im, ma) in enumerate(zip(image_sources, mask_sources)):
            # No recompression. MonoMVS/PIL/OpenCV inspect the file signature.
            link_or_copy(im, tmp / "images" / f"{i:08d}.jpg", a.copy_pixels)
            link_or_copy(
                ma, tmp / "object_masks" / f"{i:08d}.png", a.copy_pixels
            )

        from PIL import Image

        resolutions = []
        for i in range(49):
            ip = tmp / "images" / f"{i:08d}.jpg"
            mp = tmp / "object_masks" / f"{i:08d}.png"
            with Image.open(ip) as im:
                res = tuple(im.size)
                resolutions.append(res)
            with Image.open(mp) as mm:
                if tuple(mm.size) != res:
                    raise RuntimeError(
                        f"view {i}: image/mask resolution mismatch "
                        f"{res} vs {tuple(mm.size)}"
                    )

        report = {
            "schema": "gaugelock.multiscan.mvs_input_prep.v2",
            "status": "pass",
            "scan": scan,
            "raw_scene": str(raw),
            "output": str(out),
            "fixed_view_domain": list(range(49)),
            "train_reference_views": refs,
            "heldout_views": sorted(HELDOUT),
            "heldout_used_in_pair": leak,
            "minimum_sources_per_reference": min_sources,
            "images": 49,
            "object_masks": 49,
            "camera_text_files": len(cams),
            "camera_world_mat_max_abs_vs_scan24": max_world_diff,
            "scale_mat_max_abs_vs_scan24_record_only": max_scale_diff,
            "pixel_transport": (
                "byte_copy"
                if a.copy_pixels
                else "absolute_symlink_no_recompression"
            ),
            "image_resolutions_unique": sorted(
                {str(x) for x in resolutions}
            ),
            "notes": [
                "Only IDs 0..48 are exposed even if the raw IDR scan has extra views.",
                "scale_mat_* is scene normalization and is not reused by MonoMVS.",
                "pair.txt/cams are reused only after world_mat_0..48 agreement."
            ],
        }
        (tmp / "PREP_RESULT.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        tmp.rename(out)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise

    print(json.dumps(report, indent=2))
    print("MULTISCAN MVS INPUT PREP: PASS")


if __name__ == "__main__":
    main()
