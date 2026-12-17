from __future__ import annotations

from pathlib import Path

import numpy as np

from gaugelock.model import AnchorArrays


def load_free_anchor_arrays(path: Path) -> tuple[AnchorArrays, np.ndarray]:
    """Load an explicitly movable seed archive with strict shape validation."""
    required = {
        "xyz",
        "rgb",
        "normal",
        "confidence",
        "support",
        "frozen",
        "source_kind",
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(required - set(archive.files))
        if missing:
            raise RuntimeError(f"free anchor archive is missing arrays: {missing}")
        frozen = np.asarray(archive["frozen"])
        if frozen.shape != () or bool(frozen.item()):
            raise RuntimeError("free anchor archive is not marked movable")
        rgb_source = np.asarray(archive["rgb"])
        support_source = np.asarray(archive["support"])
        if rgb_source.dtype != np.uint8:
            raise RuntimeError("free anchor RGB array must be uint8")
        if not np.issubdtype(support_source.dtype, np.integer):
            raise RuntimeError("free anchor support array must be integer")
        arrays = AnchorArrays(
            xyz=np.asarray(archive["xyz"], dtype=np.float32).copy(),
            rgb=rgb_source.copy(),
            normal=np.asarray(archive["normal"], dtype=np.float32).copy(),
            confidence=np.asarray(archive["confidence"], dtype=np.float32).copy(),
            support=np.asarray(support_source, dtype=np.int32).copy(),
        )
        source_kind = np.asarray(archive["source_kind"], dtype=np.uint8).copy()

    count = len(arrays.xyz)
    shapes = {
        "xyz": arrays.xyz.shape == (count, 3),
        "rgb": arrays.rgb.shape == (count, 3),
        "normal": arrays.normal.shape == (count, 3),
        "confidence": arrays.confidence.shape == (count,),
        "support": arrays.support.shape == (count,),
        "source_kind": source_kind.shape == (count,),
    }
    if count == 0 or not all(shapes.values()):
        raise RuntimeError(f"invalid free anchor array shapes: {shapes}")
    if not (
        np.isfinite(arrays.xyz).all()
        and np.isfinite(arrays.normal).all()
        and np.isfinite(arrays.confidence).all()
    ):
        raise RuntimeError("free anchor archive contains non-finite values")
    if np.any(arrays.support <= 0):
        raise RuntimeError("free anchor archive contains unsupported seeds")
    if np.any(np.linalg.norm(arrays.normal, axis=1) <= 1e-8):
        raise RuntimeError("free anchor archive contains invalid normals")
    if not np.all((source_kind == 1) | (source_kind == 2)):
        raise RuntimeError("free anchor source_kind is invalid")
    return arrays, source_kind
