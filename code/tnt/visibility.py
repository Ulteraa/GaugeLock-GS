from __future__ import annotations

import json
from pathlib import Path

import torch

from gaugelock.camera import frustum_visible_ids


def trusted_visibility_cache(
    xyz: torch.Tensor,
    cameras: dict[int, object],
    cache: Path,
    *,
    margin: float = 0.08,
) -> tuple[dict[int, torch.Tensor], dict]:
    if cache.is_file():
        payload = torch.load(cache, map_location="cpu", weights_only=False)
        ids = {int(key): value.long() for key, value in payload["ids"].items()}
        if set(ids) != set(cameras) or int(payload["report"]["anchors"]) != len(xyz):
            raise RuntimeError("trusted visibility cache mismatch")
        return ids, payload["report"]
    rows = []
    ids = {}
    with torch.no_grad():
        for ordinal, view_id in enumerate(sorted(cameras), start=1):
            visible = frustum_visible_ids(xyz, cameras[view_id], margin=margin)
            if not len(visible):
                raise RuntimeError(f"trusted population invisible in view {view_id}")
            ids[view_id] = visible.detach().cpu().to(torch.int32)
            rows.append({"view_id": view_id, "visible": int(len(visible))})
            if ordinal == 1 or ordinal % 25 == 0 or ordinal == len(cameras):
                print(
                    json.dumps(
                        {
                            "stage": "trusted_visibility",
                            "processed": ordinal,
                            "total": len(cameras),
                            "view": view_id,
                            "visible": int(len(visible)),
                        }
                    ),
                    flush=True,
                )
    report = {
        "schema": "gaugelock.tnt.training_reconstruction.trusted_visibility.v6",
        "anchors": int(len(xyz)),
        "margin": float(margin),
        "per_view": rows,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"ids": ids, "report": report}, cache)
    return {key: value.long() for key, value in ids.items()}, report
