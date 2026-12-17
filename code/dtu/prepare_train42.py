# Consolidated from gaugelock_exp5_harness_sources/monomvsnet_scan24_train42/prepare_scan24_train42.py
from __future__ import annotations
from protocol import scene_text
import argparse
import json
import os
import re
import shutil
from pathlib import Path
import numpy as np
HELDOUT = {0, 8, 16, 24, 32, 40, 48}
ALLOWED = [i for i in range(49) if i not in HELDOUT]

def read_pair(path: Path):
    result = {}
    lines = [x.strip() for x in path.read_text().splitlines() if x.strip()]
    count = int(lines[0])
    pos = 1
    for _ in range(count):
        ref = int(lines[pos])
        pos += 1
        vals = lines[pos].split()
        pos += 1
        n = int(vals[0])
        pairs = []
        for j in range(n):
            pairs.append((int(vals[1 + 2 * j]), float(vals[2 + 2 * j])))
        result[ref] = pairs
    return result

def read_center(cam_file: Path) -> np.ndarray:
    lines = [x.strip() for x in cam_file.read_text().splitlines()]
    E = np.fromstring(' '.join(lines[1:5]), sep=' ', dtype=np.float64).reshape(4, 4)
    return -(E[:3, :3].T @ E[:3, 3])

def numeric_id(path: Path):
    m = re.search('(\\d+)', path.stem)
    return int(m.group(1)) if m else None

def choose_mask(mask_dir: Path, vid: int) -> Path | None:
    if not mask_dir.is_dir():
        return None
    candidates = [p for p in mask_dir.iterdir() if p.is_file() and numeric_id(p) == vid]
    if not candidates:
        return None
    candidates.sort(key=lambda p: (0 if re.fullmatch('\\d{3}', p.stem) else 1, len(p.name), p.name))
    return candidates[0]

def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        raise RuntimeError(f'Refusing to replace {dst}')
    dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--official-scan', type=Path, required=True)
    ap.add_argument('--idr-scan', type=Path, required=True)
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--sources', type=int, default=8)
    args = ap.parse_args()
    src = args.official_scan.resolve()
    out_root = args.output_root.resolve()
    out = out_root / scene_text('@SCENE_LOWER@')
    if out.is_symlink():
        raise RuntimeError(f'Output must not be a symlink: {out}')
    record = out / 'PREP_RESULT.json'
    if out.exists() and any(out.iterdir()):
        if record.is_file():
            old = json.loads(record.read_text())
            links_ok = all((out/name).is_symlink() and (out/name).resolve() == src/name for name in ('images','cams'))
            masks_ok = all(any((out/'object_masks').glob(f'{i:08d}.*')) for i in range(49))
            if (old.get('status') == 'complete' and old.get('official_scan') == str(src)
                    and old.get('idr_scan') == str(args.idr_scan.resolve())
                    and old.get('sources_per_reference') == args.sources and links_ok and masks_ok
                    and (out/'pair.txt').is_file()):
                existing = read_pair(out/'pair.txt')
                if (set(existing) == set(ALLOWED) and all(len(pairs) == args.sources
                        and all(s in ALLOWED and s != ref for s, _ in pairs) for ref, pairs in existing.items())):
                    print(f'Already prepared: {record}')
                    return
        raise RuntimeError(f'Refusing to overwrite incomplete or different preparation: {out}')
    if not 1 <= args.sources < len(ALLOWED):
        raise ValueError('sources must be between 1 and 41')
    for name in ['images', 'cams']:
        p = src / name
        if not p.is_dir():
            raise SystemExit(f'STOP: missing {p}')
    mask_src = args.idr_scan.resolve() / 'mask'
    masks = {vid: choose_mask(mask_src, vid) for vid in range(49)}
    if any(p is None for p in masks.values()):
        raise RuntimeError(f'Expected all 49 object masks in {mask_src}')
    original = read_pair(src / 'pair.txt')
    centers = {i: read_center(src / 'cams' / f'{i:08d}_cam.txt') for i in range(49)}
    selected = {}
    for ref in ALLOWED:
        ranked = [(s, score) for s, score in original.get(ref, []) if s in ALLOWED and s != ref]
        used = {s for s, _ in ranked}
        if len(ranked) < args.sources:
            supplements = sorted([j for j in ALLOWED if j != ref and j not in used], key=lambda j: float(np.linalg.norm(centers[j] - centers[ref])))
            floor = min([x[1] for x in ranked], default=1.0)
            ranked.extend(((j, floor * 0.5 ** (k + 1)) for k, j in enumerate(supplements)))
        selected[ref] = ranked[:args.sources]
        if len(selected[ref]) != args.sources:
            raise SystemExit(f'STOP: ref {ref} has only {len(selected[ref])} sources')
    pair_lines = [str(len(ALLOWED))]
    for ref in ALLOWED:
        pair_lines.append(str(ref))
        pairs = selected[ref]
        pair_lines.append(str(len(pairs)) + ' ' + ' '.join((f'{s} {score:.8f}' for s, score in pairs)))
    out.mkdir(parents=True, exist_ok=True)
    for name in ('images', 'cams'):
        link_or_copy(src/name, out/name)
    (out / 'pair.txt').write_text('\n'.join(pair_lines) + '\n')
    mask_out = out / 'object_masks'
    mask_out.mkdir(exist_ok=True)
    mask_map = {}
    for vid in range(49):
        p = masks[vid]
        if p is not None:
            dst = mask_out / f'{vid:08d}{p.suffix.lower()}'
            dst.symlink_to(p.resolve())
            mask_map[vid] = str(p)
    (out_root / scene_text('@SCENE_LOWER@_train42.txt')).write_text(scene_text('@SCENE_LOWER@\n'))
    manifest = {'schema': scene_text('gagelock.monomvsnet.@SCENE_LOWER@.train42.v1'), 'official_scan': str(src), 'output_scan': str(out), 'train_ids': ALLOWED, 'heldout_ids': sorted(HELDOUT), 'sources_per_reference': args.sources, 'mask_views': sorted(mask_map), 'all_sources_exclude_heldout': all((s not in HELDOUT for pairs in selected.values() for s, _ in pairs))}
    assert len(ALLOWED) == 42
    assert manifest['all_sources_exclude_heldout']
    assert len(mask_map) == 49, f"{scene_text('expected @VIEW_COUNT@ masks, found ')}{len(mask_map)}"
    manifest.update(status='complete', idr_scan=str(args.idr_scan.resolve()))
    record.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))
    print(scene_text('@SCENE_UPPER@ 42/7 PREPARATION: PASS'))
if __name__ == '__main__':
    main()
