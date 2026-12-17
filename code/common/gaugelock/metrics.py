from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .data import Scene, compose_target
from .utils import psnr, save_gray, save_rgb


def gaussian_window(window_size: int, sigma: float, channels: int,
                    device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    g = g / g.sum()
    window = (g[:, None] @ g[None, :]).view(1, 1, window_size, window_size)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def ssim_value(x: torch.Tensor, y: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    if x.ndim == 3:
        x = x.unsqueeze(0)
        y = y.unsqueeze(0)
    channels = x.shape[1]
    window = gaussian_window(window_size, 1.5, channels, x.device, x.dtype)
    pad = window_size // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)
    mu_x2, mu_y2, mu_xy = mu_x.square(), mu_y.square(), mu_x * mu_y
    sigma_x2 = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y2
    sigma_xy = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    score = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    )
    return score.mean()


def silhouette_confusion(pred: torch.Tensor, gt: torch.Tensor) -> dict[str, float]:
    pred = pred.bool()
    gt = gt.bool()
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return {"precision": precision, "recall": recall, "iou": iou}


def evaluate(scene: Scene, model, rasterizer, cameras: dict[int, object],
             visible_ids: dict[int, torch.Tensor], view_ids: list[int],
             output_dir: Path, *, lpips_model=None, save_images: bool = True) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    model.eval()
    with torch.no_grad():
        for view_id in view_ids:
            view = scene.views[view_id]
            ids = visible_ids[view_id]
            if ids.device != model.xyz.device:
                ids = ids.to(device=model.xyz.device, dtype=torch.long, non_blocking=True)
            components = model.component_tensors(ids)
            out = rasterizer(components, cameras[view_id])
            pred = out["rgb"].clamp(0, 1)
            target, mask = compose_target(view, pred.device)
            conf = silhouette_confusion(out["alpha"][0] > 0.5, mask > 0.5)
            row = {
                "view_id": int(view_id),
                "psnr": psnr(pred, target),
                "foreground_psnr": psnr(pred, target, mask),
                "ssim": float(ssim_value(pred, target).detach().cpu()),
                "alpha_iou": float(conf["iou"]),
                "alpha_precision": float(conf["precision"]),
                "alpha_recall": float(conf["recall"]),
                "alpha_mean": float(out["alpha"].mean().detach().cpu()),
                "visible_anchors": int(len(ids)),
                "visible_primitives": int(len(ids) * model.components),
            }
            if lpips_model is not None:
                row["lpips"] = float(lpips_model(pred[None] * 2 - 1, target[None] * 2 - 1).mean().detach().cpu())
            rows.append(row)
            if save_images:
                save_rgb(output_dir / f"view_{view_id:02d}_rgb.png", pred)
                save_rgb(output_dir / f"view_{view_id:02d}_gt.png", target)
                save_gray(output_dir / f"view_{view_id:02d}_alpha.png", out["alpha"])
    keys = ["psnr", "foreground_psnr", "ssim", "alpha_iou", "alpha_precision", "alpha_recall", "alpha_mean"]
    aggregate = {"views": len(rows)}
    for key in keys:
        aggregate[key] = float(np.nanmean([r[key] for r in rows]))
    if lpips_model is not None:
        aggregate["lpips"] = float(np.mean([r["lpips"] for r in rows]))
    return {"aggregate": aggregate, "per_view": rows}


def make_contact_sheet(metrics_dir: Path, view_ids: list[int], output: Path,
                       title: str = "GaugeLock-GS") -> None:
    panels = []
    for view_id in view_ids:
        gt_path = metrics_dir / f"view_{view_id:02d}_gt.png"
        pred_path = metrics_dir / f"view_{view_id:02d}_rgb.png"
        alpha_path = metrics_dir / f"view_{view_id:02d}_alpha.png"
        if not (gt_path.exists() and pred_path.exists() and alpha_path.exists()):
            continue
        gt = Image.open(gt_path).convert("RGB")
        pred = Image.open(pred_path).convert("RGB")
        alpha = Image.open(alpha_path).convert("L").convert("RGB")
        panels.append((view_id, gt, pred, alpha))
    if not panels:
        return
    w, h = panels[0][1].size
    label_h = 28
    canvas = Image.new("RGB", (3 * w, len(panels) * (h + label_h) + 36), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), title, fill="black")
    y = 36
    for view_id, gt, pred, alpha in panels:
        draw.text((4, y + 4), f"view {view_id} GT", fill="black")
        draw.text((w + 4, y + 4), "render", fill="black")
        draw.text((2 * w + 4, y + 4), "alpha", fill="black")
        canvas.paste(gt, (0, y + label_h))
        canvas.paste(pred, (w, y + label_h))
        canvas.paste(alpha, (2 * w, y + label_h))
        y += h + label_h
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
