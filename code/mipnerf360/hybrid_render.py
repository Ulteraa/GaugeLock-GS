# Consolidated from GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/GaugeLock_MipNeRF360_Bonsai_DenseCOLMAP_NoBirth100K_v4_2/hybrid_render.py
from __future__ import annotations
from protocol import scene_text
from pathlib import Path
import numpy as np
import torch
from gaugelock.data import compose_target
from gaugelock.metrics import make_contact_sheet, silhouette_confusion, ssim_value
from gaugelock.utils import psnr, save_gray, save_rgb
COMPONENT_KEYS = ('means3D', 'scales', 'rotations', 'opacities', 'shs')

def concatenate_components(trusted: dict[str, torch.Tensor], free: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Join both populations before rasterization and depth sorting.

    This is deliberately not image-space compositing. The native 2DGS
    rasterizer receives one primitive list, so trusted and free primitives
    occlude each other according to camera-space depth.
    """
    if int(trusted['sh_degree']) != int(free['sh_degree']):
        raise RuntimeError('trusted/free SH degree mismatch')
    result = {key: torch.cat((trusted[key], free[key]), dim=0).contiguous() for key in COMPONENT_KEYS}
    result['sh_degree'] = int(trusted['sh_degree'])
    result['trusted_count'] = int(len(trusted['means3D']))
    result['free_count'] = int(len(free['means3D']))
    return result

def render_unified(*, trusted_model, free_model, rasterizer, camera, trusted_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    trusted = trusted_model.component_tensors(trusted_ids)
    free = free_model.component_tensors()
    combined = concatenate_components(trusted, free)
    rendered = rasterizer(combined, camera)
    rendered['trusted_count'] = combined['trusted_count']
    rendered['free_count'] = combined['free_count']
    return rendered

def evaluate_reconstruction_views(*, label: str, output: Path, scene, trusted_model, free_model, rasterizer, cameras, trusted_visibility: dict[int, torch.Tensor], view_ids: list[int], save_artifacts: bool=True, diagnostic_components: bool=True) -> dict:
    directory = output / 'metrics' / label
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    trusted_model.eval()
    free_model.eval()
    with torch.no_grad():
        for view_id in view_ids:
            device = free_model.xyz.device
            ids = trusted_visibility[view_id].to(device=device, dtype=torch.long)
            trusted_components = trusted_model.component_tensors(ids)
            free_components = free_model.component_tensors()
            combined = concatenate_components(trusted_components, free_components)
            out = rasterizer(combined, cameras[view_id])
            trusted_only = rasterizer(trusted_components, cameras[view_id]) if diagnostic_components else None
            free_only = rasterizer(free_components, cameras[view_id]) if diagnostic_components else None
            pred = out['rgb'].clamp(0, 1)
            target, mask = compose_target(scene.views[view_id], device, background=(0.0, 0.0, 0.0))
            conf = silhouette_confusion(out['alpha'][0] > 0.5, mask > 0.5)
            row = {'view_id': int(view_id), 'mse': float(torch.mean((pred - target) ** 2).cpu()), 'psnr': psnr(pred, target), 'foreground_psnr': psnr(pred, target, mask), 'ssim': float(ssim_value(pred, target).cpu()), 'alpha_iou': float(conf['iou']), 'alpha_precision': float(conf['precision']), 'alpha_recall': float(conf['recall']), 'alpha_mean': float(out['alpha'].mean().cpu()), 'trusted_visible': int(len(ids)), 'free_primitives': int(free_model.num_primitives)}
            if diagnostic_components:
                row['trusted_alpha_mean_diagnostic'] = float(trusted_only['alpha'].mean().cpu())
                row['free_alpha_mean_diagnostic'] = float(free_only['alpha'].mean().cpu())
            rows.append(row)
            if save_artifacts:
                save_rgb(directory / f'view_{view_id:02d}_rgb.png', pred)
                save_rgb(directory / f'view_{view_id:02d}_gt.png', target)
                save_gray(directory / f'view_{view_id:02d}_alpha.png', out['alpha'])
                if diagnostic_components:
                    save_gray(directory / f'view_{view_id:02d}_trusted_alpha.png', trusted_only['alpha'])
                    save_gray(directory / f'view_{view_id:02d}_free_alpha.png', free_only['alpha'])
            del out, trusted_components, free_components, combined, pred, target
            if trusted_only is not None:
                del trusted_only
            if free_only is not None:
                del free_only
    aggregate = {'views': len(rows)}
    for key in ('mse', 'psnr', 'foreground_psnr', 'ssim', 'alpha_iou', 'alpha_precision', 'alpha_recall', 'alpha_mean'):
        aggregate[key] = float(np.mean([row[key] for row in rows]))
    if diagnostic_components:
        for key in ('trusted_alpha_mean_diagnostic', 'free_alpha_mean_diagnostic'):
            aggregate[key] = float(np.mean([row[key] for row in rows]))
    aggregate['mean_per_view_psnr_db'] = aggregate['psnr']
    aggregate['psnr_from_mean_mse_db'] = float(-10.0 * np.log10(max(aggregate['mse'], 1e-12)))
    aggregate['minimum_per_view_psnr_db'] = float(min((row['psnr'] for row in rows)))
    aggregate['maximum_per_view_psnr_db'] = float(max((row['psnr'] for row in rows)))
    sheet = None
    if save_artifacts:
        sheet_path = output / 'metrics' / f'{label}_contact_sheet.png'
        make_contact_sheet(directory, view_ids, sheet_path, title=f"{scene_text('Mip-NeRF 360 @SCENE_TITLE@ transductive held-out rendering: ')}{label}")
        sheet = str(sheet_path)
    return {'metrics': {'aggregate': aggregate, 'per_view': rows}, 'contact_sheet': sheet}
evaluate_train_probes = evaluate_reconstruction_views
