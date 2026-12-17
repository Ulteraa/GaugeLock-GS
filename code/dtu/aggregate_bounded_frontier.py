#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import matplotlib.pyplot as plt


def key_for_radius(r: float) -> str:
    return 'inf' if math.isinf(r) else str(r).replace('.', 'p')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frontier-dir', type=Path, required=True)
    args = ap.parse_args()
    manifest = json.loads((args.frontier_dir / 'CLOUD_MANIFEST.json').read_text())
    sweep = json.loads((args.frontier_dir / 'BOUNDED_CENTER_SWEEP.json').read_text())
    render_by_radius = {0.0: {'final': sweep['frozen_k1']}}
    for row in sweep['bounded_runs']:
        render_by_radius[float(row['radius_mm'])] = row
    rows = []
    for c in manifest['clouds']:
        name = c['name']
        if name == 'frozen':
            res = json.loads((args.frontier_dir / 'eval_frozen' / 'results.json').read_text())
            rr = sweep['frozen_k1']
            radius = 0.0
            med = 0.0
            p95 = 0.0
        else:
            radius = float(c['radius_mm'])
            tag = key_for_radius(radius)
            res = json.loads((args.frontier_dir / f'eval_bounded_r_{tag}' / 'results.json').read_text())
            rr = render_by_radius[radius]['final']
            med = render_by_radius[radius]['displacement_euclidean_mm']['median']
            p95 = render_by_radius[radius]['displacement_euclidean_mm']['p95']
        rows.append({
            'name': name,
            'radius_mm': radius,
            'psnr': rr['psnr'],
            'ssim': rr['ssim'],
            'accuracy_mm': res['mean_d2s'],
            'completeness_mm': res['mean_s2d'],
            'overall_mm': res['overall'],
            'median_displacement_mm': med,
            'p95_displacement_mm': p95,
        })
    rows.sort(key=lambda x: (math.isinf(x['radius_mm']), x['radius_mm']))
    out = {'schema': 'gaugelock.scan24.bounded_geometry_frontier.v1', 'status': 'complete', 'rows': rows}
    (args.frontier_dir / 'BOUNDED_GEOMETRY_FRONTIER.json').write_text(json.dumps(out, indent=2) + '\n')
    md = ['# GaugeLock Scan24 bounded geometry–appearance frontier', '', '| radius mm | PSNR ↑ | SSIM ↑ | DTU Acc. ↓ | DTU Comp. ↓ | DTU Overall ↓ | median move (mm) | p95 move (mm) |', '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        tag = '0' if r['radius_mm'] == 0 else ('inf' if math.isinf(r['radius_mm']) else f"{r['radius_mm']:.4f}")
        md.append(f"| {tag} | {r['psnr']:.4f} | {r['ssim']:.5f} | {r['accuracy_mm']:.4f} | {r['completeness_mm']:.4f} | {r['overall_mm']:.4f} | {r['median_displacement_mm']:.4f} | {r['p95_displacement_mm']:.4f} |")
    (args.frontier_dir / 'BOUNDED_GEOMETRY_FRONTIER.md').write_text('\n'.join(md) + '\n')
    fig = plt.figure(figsize=(6.6, 4.6)); ax = fig.add_subplot(111)
    xs = [r['overall_mm'] for r in rows]; ys = [r['psnr'] for r in rows]
    ax.plot(xs, ys, marker='o')
    for r, x, y in zip(rows, xs, ys):
        label = 'ρ=∞' if math.isinf(r['radius_mm']) else f"ρ={r['radius_mm']:g}"
        if r['radius_mm'] == 0:
            label = 'ρ=0'
        ax.annotate(label, (x, y), xytext=(5, 5), textcoords='offset points', fontsize=8)
    ax.set_xlabel('DTU overall error (mm) ↓')
    ax.set_ylabel('Held-out PSNR (dB) ↑')
    ax.grid(True, alpha=.25)
    fig.tight_layout()
    fig.savefig(args.frontier_dir / 'PSNR_VS_BOUNDED_DTU_GEOMETRY.png', dpi=180)
    plt.close(fig)
    print('\n'.join(md))
    print(f"\nSaved: {args.frontier_dir / 'BOUNDED_GEOMETRY_FRONTIER.json'}")

if __name__ == '__main__':
    main()
