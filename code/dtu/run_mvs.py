# Consolidated from gaugelock_exp5_harness_sources/monomvsnet_scan24_train42/run_scan24_train42.py
from __future__ import annotations
from protocol import scene_text
import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
import subprocess
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader
HELDOUT = {0, 8, 16, 24, 32, 40, 48}
DYN_S, DYN_E = (1, 11)
DIST_BASE = 0.5
REL_DIFF_BASE = 1.0 / 1000.0

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def read_pair_file(path: Path):
    data = []
    lines = [x.strip() for x in path.read_text().splitlines() if x.strip()]
    n = int(lines[0])
    pos = 1
    for _ in range(n):
        ref = int(lines[pos])
        pos += 1
        vals = lines[pos].split()
        pos += 1
        m = int(vals[0])
        src = [int(vals[1 + 2 * j]) for j in range(m)]
        data.append((ref, src))
    return data

def read_cam(path: Path):
    lines = [x.strip() for x in path.read_text().splitlines()]
    E = np.fromstring(' '.join(lines[1:5]), sep=' ', dtype=np.float32).reshape(4, 4)
    K = np.fromstring(' '.join(lines[7:10]), sep=' ', dtype=np.float32).reshape(3, 3)
    return (K, E)

def write_cam(path: Path, cam: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as f:
        f.write('extrinsic\n')
        for row in cam[0, :4, :4]:
            f.write(' '.join(map(str, row.tolist())) + '\n')
        f.write('\nintrinsic\n')
        for row in cam[1, :3, :3]:
            f.write(' '.join(map(str, row.tolist())) + '\n')
        f.write('\n' + ' '.join(map(str, cam[1, 3, :4].tolist())) + '\n')

def save_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, normals: np.ndarray | None=None, confidence: np.ndarray | None=None, support: np.ndarray | None=None):
    fields = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    if normals is not None:
        fields += [('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4')]
    if confidence is not None:
        fields += [('confidence', 'f4')]
    if support is not None:
        fields += [('support', 'u1')]
    arr = np.empty(len(xyz), dtype=fields)
    arr['x'], arr['y'], arr['z'] = (xyz[:, 0], xyz[:, 1], xyz[:, 2])
    arr['red'], arr['green'], arr['blue'] = (rgb[:, 0], rgb[:, 1], rgb[:, 2])
    if normals is not None:
        arr['nx'], arr['ny'], arr['nz'] = (normals[:, 0], normals[:, 1], normals[:, 2])
    if confidence is not None:
        arr['confidence'] = confidence
    if support is not None:
        arr['support'] = np.clip(support, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(arr, 'vertex')], text=False).write(str(path))

def read_mask(mask_dir: Path, vid: int, shape_hw):
    candidates = sorted(mask_dir.glob(f'{vid:08d}.*'))
    if not candidates:
        raise FileNotFoundError(f'missing object mask for view {vid}')
    m = np.array(Image.open(candidates[0]).convert('L'))
    m = cv2.resize(m, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127

def reproject_with_depth(depth_ref, K_ref, E_ref, depth_src, K_src, E_src):
    h, w = depth_ref.shape
    x_ref, y_ref = np.meshgrid(np.arange(w), np.arange(h))
    flat_x, flat_y = (x_ref.reshape(-1), y_ref.reshape(-1))
    xyz_ref = np.linalg.inv(K_ref) @ (np.vstack((flat_x, flat_y, np.ones_like(flat_x))) * depth_ref.reshape(-1))
    xyz_src = (E_src @ np.linalg.inv(E_ref) @ np.vstack((xyz_ref, np.ones_like(flat_x))))[:3]
    Kxyz = K_src @ xyz_src
    xy_src = Kxyz[:2] / np.maximum(Kxyz[2:3], 1e-08)
    map_x = xy_src[0].reshape(h, w).astype(np.float32)
    map_y = xy_src[1].reshape(h, w).astype(np.float32)
    sampled = cv2.remap(depth_src, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    xyz_src2 = np.linalg.inv(K_src) @ (np.vstack((xy_src, np.ones_like(flat_x))) * sampled.reshape(-1))
    xyz_back = (E_ref @ np.linalg.inv(E_src) @ np.vstack((xyz_src2, np.ones_like(flat_x))))[:3]
    depth_back = xyz_back[2].reshape(h, w).astype(np.float32)
    Kback = K_ref @ xyz_back
    xy_back = Kback[:2] / np.maximum(Kback[2:3], 1e-08)
    return (depth_back, xy_back[0].reshape(h, w), xy_back[1].reshape(h, w))

def consistency_masks(depth_ref, K_ref, E_ref, depth_src, K_src, E_src):
    h, w = depth_ref.shape
    x_ref, y_ref = np.meshgrid(np.arange(w), np.arange(h))
    depth_back, x_back, y_back = reproject_with_depth(depth_ref, K_ref, E_ref, depth_src, K_src, E_src)
    dist = np.sqrt((x_back - x_ref) ** 2 + (y_back - y_ref) ** 2)
    rel = np.abs(depth_back - depth_ref) / np.maximum(depth_ref, 1e-08)
    masks = []
    for i in range(DYN_S, DYN_E):
        threshold = math.log(max(i, 1.05), 10) * REL_DIFF_BASE
        masks.append((dist < i * DIST_BASE) & (rel < threshold) & (depth_back > 0))
    depth_back = depth_back.copy()
    depth_back[~masks[-1]] = 0
    return (masks, depth_back)

def voxel_downsample(xyz, rgb, conf, support, voxel):
    if voxel <= 0 or len(xyz) == 0:
        return (xyz, rgb, conf, support)
    keys = np.floor(xyz / voxel).astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    keys = keys[order]
    xyz = xyz[order]
    rgb = rgb[order]
    conf = conf[order]
    support = support[order]
    start = np.r_[0, 1 + np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1))]
    count = np.diff(np.r_[start, len(keys)]).astype(np.float32)
    xyz_o = np.add.reduceat(xyz, start, axis=0) / count[:, None]
    rgb_o = np.clip(np.add.reduceat(rgb.astype(np.float32), start, axis=0) / count[:, None], 0, 255).astype(np.uint8)
    conf_o = np.maximum.reduceat(conf, start)
    support_o = np.maximum.reduceat(support, start)
    return (xyz_o.astype(np.float32), rgb_o, conf_o.astype(np.float32), support_o.astype(np.int32))

def estimate_normals(points, camera_centers, k=20, batch=40000):
    if len(points) < k:
        return np.zeros_like(points)
    tree = cKDTree(points)
    normals = np.empty_like(points, dtype=np.float32)
    view_center = camera_centers.mean(axis=0)
    for lo in range(0, len(points), batch):
        hi = min(lo + batch, len(points))
        _, idx = tree.query(points[lo:hi], k=k, workers=-1)
        nbr = points[idx]
        center = nbr.mean(axis=1, keepdims=True)
        q = nbr - center
        cov = np.einsum('bnc,bnd->bcd', q, q) / float(k)
        _, vec = np.linalg.eigh(cov)
        n = vec[:, :, 0]
        toward = view_center[None] - points[lo:hi]
        flip = np.einsum('bi,bi->b', n, toward) < 0
        n[flip] *= -1
        normals[lo:hi] = n.astype(np.float32)
    return normals

def approximate_gt_audit(pred: np.ndarray, gt_path: Path, max_gt=1000000):
    if not gt_path.is_file() or len(pred) == 0:
        return None
    gt_data = PlyData.read(str(gt_path))['vertex'].data
    gt = np.column_stack([gt_data['x'], gt_data['y'], gt_data['z']]).astype(np.float32)
    rng = np.random.default_rng(0)
    if len(gt) > max_gt:
        gt = gt[rng.choice(len(gt), max_gt, replace=False)]
    t_gt = cKDTree(gt)
    d_acc = t_gt.query(pred, k=1, workers=-1)[0]
    t_pr = cKDTree(pred)
    d_comp = t_pr.query(gt, k=1, workers=-1)[0]
    out = {'warning': 'Approximate nearest-neighbour audit; not the official DTU ObsMask/plane evaluator.', 'gt_points_sampled': int(len(gt)), 'accuracy_mean_mm': float(d_acc.mean()), 'accuracy_median_mm': float(np.median(d_acc)), 'accuracy_p95_mm': float(np.percentile(d_acc, 95)), 'completeness_mean_mm': float(d_comp.mean()), 'chamfer_l1_mm': float(0.5 * (d_acc.mean() + d_comp.mean()))}
    for tau in [0.5, 1.0, 2.0, 5.0]:
        p = float((d_acc < tau).mean())
        r = float((d_comp < tau).mean())
        out[f'precision_{tau:g}mm'] = p
        out[f'recall_{tau:g}mm'] = r
        out[f'fscore_{tau:g}mm'] = 2 * p * r / (p + r + 1e-12)
    return out

def make_previews(out: Path, refs, depth_records, xyz, rgb):
    prev = out / 'previews'
    prev.mkdir(exist_ok=True)
    chosen = refs[:6]
    fig, axes = plt.subplots(len(chosen), 3, figsize=(12, 3 * len(chosen)))
    for row, vid in enumerate(chosen):
        rec = depth_records[vid]
        img = cv2.cvtColor(cv2.imread(str(rec['image'])), cv2.COLOR_BGR2RGB)
        depth = rec['depth']
        conf = rec['confidence']
        axes[row, 0].imshow(img)
        axes[row, 0].set_title(f'view {vid} RGB')
        axes[row, 1].imshow(depth, cmap='viridis')
        axes[row, 1].set_title('MonoMVSNet depth')
        axes[row, 2].imshow(conf, cmap='magma', vmin=0, vmax=1)
        axes[row, 2].set_title('confidence')
        for a in axes[row]:
            a.axis('off')
    fig.tight_layout()
    fig.savefig(prev / 'depth_contact_sheet.png', dpi=160)
    plt.close(fig)
    if len(xyz):
        rng = np.random.default_rng(0)
        idx = rng.choice(len(xyz), min(120000, len(xyz)), replace=False)
        p = xyz[idx]
        c = rgb[idx] / 255.0
        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(121, projection='3d')
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=c, s=0.2)
        ax.set_title('frozen point cloud')
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.scatter(p[:, 0], p[:, 2], p[:, 1], c=c, s=0.2)
        ax2.set_title('alternate projection')
        for a in [ax, ax2]:
            a.set_box_aspect((1, 1, 1))
            a.set_axis_off()
        fig.tight_layout()
        fig.savefig(prev / 'cloud_preview.png', dpi=180)
        plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, default=Path('/workspace/external/MonoMVSNet'))
    ap.add_argument('--data-root', type=Path, default=Path('/workspace/data/MonoMVSNet/dtu_test_train42'))
    ap.add_argument('--output', type=Path, default=Path(scene_text('/workspace/monomvsnet_@SCENE_LOWER@_train42_n9')))
    ap.add_argument('--checkpoint', type=Path, default=Path('/workspace/external/MonoMVSNet/checkpoints/dtu/dtu_best.ckpt'))
    ap.add_argument('--num-view', type=int, default=9)
    ap.add_argument('--max-h', type=int, default=832)
    ap.add_argument('--max-w', type=int, default=1152)
    ap.add_argument('--confidence', type=float, default=0.55)
    ap.add_argument('--voxel-mm', type=float, default=0.4)
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    repo = args.repo.resolve()
    data_root = args.data_root.resolve()
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'STOP: refusing to overwrite nonempty output: {out}')
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    from datasets import find_dataset_def
    from datasets.data_io import read_pfm, save_pfm
    from models import MonoMVSNet
    from utils import tocuda, tensor2numpy
    pair_path = data_root / scene_text('@SCENE_LOWER@/pair.txt')
    pair_data = read_pair_file(pair_path)
    refs = [r for r, _ in pair_data]
    assert len(refs) == 42 and (not set(refs) & HELDOUT)
    assert all((not set(src) & HELDOUT for _, src in pair_data))
    dataset_cls = find_dataset_def('general_eval_vit')
    dataset = dataset_cls(str(data_root), [scene_text('@SCENE_LOWER@')], 'test', args.num_view, 1.06, max_h=args.max_h, max_w=args.max_w, fix_res=False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers, drop_last=False)
    model = MonoMVSNet(arch_mode='fpn', reg_net='reg2d', num_stage=4, fpn_base_channel=8, reg_channel=8, stage_splits=[8, 8, 4, 4], depth_interals_ratio=[0.5, 0.5, 0.5, 0.5], group_cor=True, group_cor_dim=[8, 8, 4, 4], inverse_depth=True, agg_type='ConvBnReLU3D', attn_temp=2, mono_sampling=True, edge_guide=True, attention=True, max_h=832, max_w=args.max_w)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'], strict=True)
    model = nn.DataParallel(model).cuda().eval()
    torch.cuda.reset_peak_memory_stats()
    infer_start = time.time()
    depth_records = {}
    camera_centers = []
    with torch.no_grad():
        for bi, sample in enumerate(loader):
            filenames = sample['filename']
            sample_cuda = tocuda(sample)
            torch.cuda.synchronize()
            t0 = time.time()
            outputs = model(sample_cuda['imgs'], sample_cuda['imgs_raw'], sample_cuda['proj_matrices'], sample_cuda['depth_values'])
            torch.cuda.synchronize()
            dt = time.time() - t0
            outputs_np = tensor2numpy(outputs)
            cams = sample['proj_matrices']['stage4'].numpy()
            imgs = sample['imgs']
            for filename, cam, img, depth, conf in zip(filenames, cams, imgs, outputs_np['depth'], outputs_np['photometric_confidence']):
                vid = int(Path(filename.format('x', '')).name)
                cam = cam[0]
                K, E = (cam[1, :3, :3], cam[0, :4, :4])
                camera_centers.append(-(E[:3, :3].T @ E[:3, 3]))
                depth_path = out / filename.format('depth_est', '.pfm')
                conf_path = out / filename.format('confidence', '.pfm')
                cam_path = out / filename.format('cams', '_cam.txt')
                img_path = out / filename.format('images', '.jpg')
                for p in [depth_path, conf_path, cam_path, img_path]:
                    p.parent.mkdir(parents=True, exist_ok=True)
                save_pfm(str(depth_path), depth.astype(np.float32))
                save_pfm(str(conf_path), conf.astype(np.float32))
                write_cam(cam_path, cam)
                x = img[0]
                std = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)
                mean = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
                x = (x * std + mean).permute(1, 2, 0).cpu().numpy()
                x = np.clip(x * 255, 0, 255).astype(np.uint8)
                cv2.imwrite(str(img_path), cv2.cvtColor(x, cv2.COLOR_RGB2BGR))
                depth_records[vid] = {'depth': depth.astype(np.float32), 'confidence': conf.astype(np.float32), 'image': img_path, 'cam': cam_path}
            del sample_cuda, outputs
            print(json.dumps({'stage': 'inference', 'index': bi + 1, 'total': len(loader), 'seconds': dt, 'ref': vid}), flush=True)
    infer_seconds = time.time() - infer_start
    all_xyz = []
    all_rgb = []
    all_conf = []
    all_support = []
    per_view = []
    mask_dir = data_root / scene_text('@SCENE_LOWER@/object_masks')
    for ref, srcs in pair_data:
        dref = read_pfm(str(out / f"{scene_text('@SCENE_LOWER@/depth_est/')}{ref:08d}.pfm"))[0]
        conf = read_pfm(str(out / f"{scene_text('@SCENE_LOWER@/confidence/')}{ref:08d}.pfm"))[0]
        Kref, Eref = read_cam(out / f"{scene_text('@SCENE_LOWER@/cams/')}{ref:08d}_cam.txt")
        img = np.array(Image.open(out / f"{scene_text('@SCENE_LOWER@/images/')}{ref:08d}.jpg").convert('RGB'))
        object_mask = read_mask(mask_dir, ref, dref.shape)
        photo = conf > args.confidence
        sums = [np.zeros_like(dref, dtype=np.int16) for _ in range(DYN_E - DYN_S)]
        depth_sum = np.zeros_like(dref, dtype=np.float64)
        support_last = np.zeros_like(dref, dtype=np.int16)
        for src in srcs:
            dsrc = read_pfm(str(out / f"{scene_text('@SCENE_LOWER@/depth_est/')}{src:08d}.pfm"))[0]
            Ksrc, Esrc = read_cam(out / f"{scene_text('@SCENE_LOWER@/cams/')}{src:08d}_cam.txt")
            masks, depth_back = consistency_masks(dref, Kref, Eref, dsrc, Ksrc, Esrc)
            for j, m in enumerate(masks):
                sums[j] += m.astype(np.int16)
            support_last += masks[-1].astype(np.int16)
            depth_sum += depth_back
        geo = support_last >= DYN_E
        for i in range(DYN_S, DYN_E):
            geo |= sums[i - DYN_S] >= i
        avg_depth = (depth_sum + dref) / (support_last + 1)
        avg_depth[conf > 0.75] = dref[conf > 0.75]
        final = photo & geo & object_mask & np.isfinite(avg_depth) & (avg_depth > 0)
        mask_out = out / 'masks'
        mask_out.mkdir(exist_ok=True)
        for name, m in [('photo', photo), ('geo', geo), ('object', object_mask), ('final', final)]:
            cv2.imwrite(str(mask_out / f'{ref:08d}_{name}.png'), m.astype(np.uint8) * 255)
        y, x = np.where(final)
        depth = avg_depth[final]
        xyz_cam = np.linalg.inv(Kref) @ (np.vstack((x, y, np.ones_like(x))) * depth)
        xyz_world = (np.linalg.inv(Eref) @ np.vstack((xyz_cam, np.ones_like(x))))[:3].T.astype(np.float32)
        all_xyz.append(xyz_world)
        all_rgb.append(img[final].astype(np.uint8))
        all_conf.append(conf[final].astype(np.float32))
        all_support.append(support_last[final].astype(np.int16))
        per_view.append({'view_id': ref, 'sources': srcs, 'photo_fraction': float(photo.mean()), 'geo_fraction': float(geo.mean()), 'object_fraction': float(object_mask.mean()), 'final_fraction': float(final.mean()), 'points': int(final.sum())})
        print(json.dumps({'stage': 'fusion', 'ref': ref, 'points': int(final.sum())}), flush=True)
    xyz = np.concatenate(all_xyz) if all_xyz else np.empty((0, 3), np.float32)
    rgb = np.concatenate(all_rgb) if all_rgb else np.empty((0, 3), np.uint8)
    conf = np.concatenate(all_conf) if all_conf else np.empty((0,), np.float32)
    support = np.concatenate(all_support) if all_support else np.empty((0,), np.int16)
    save_ply(out / scene_text('mvsnet@SCAN_PAD@_train42_n9_raw.ply'), xyz, rgb, confidence=conf, support=support)
    xyz_v, rgb_v, conf_v, support_v = voxel_downsample(xyz, rgb, conf, support, args.voxel_mm)
    normals = estimate_normals(xyz_v, np.asarray(camera_centers, dtype=np.float32), k=20)
    save_ply(out / scene_text('mvsnet@SCAN_PAD@_train42_n9_frozen.ply'), xyz_v, rgb_v, normals, conf_v, support_v)
    np.savez_compressed(out / 'anchors_frozen.npz', xyz=xyz_v, rgb=rgb_v, normal=normals, confidence=conf_v, support=support_v, frozen=np.array(True))
    audit = approximate_gt_audit(xyz_v, Path(scene_text('/workspace/data/DTU/dtu_eval/Points/Points/stl/stl@SCAN_PAD@_total.ply')))
    make_previews(out, refs, depth_records, xyz_v, rgb_v)
    result = {'schema': scene_text('gagelock.monomvsnet.@SCENE_LOWER@.train42_n9.v1'), 'status': 'complete', 'official_repo': 'JianfeiJ/MonoMVSNet', 'repo_commit': subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip(), 'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256_file(args.checkpoint), 'train_reference_views': refs, 'heldout_views': sorted(HELDOUT), 'heldout_used_for_geometry': sorted((set(refs) | {x for _, s in pair_data for x in s}) & HELDOUT), 'num_view_per_prediction': args.num_view, 'resolution_limit': [args.max_w, args.max_h], 'raw_points': int(len(xyz)), 'frozen_points': int(len(xyz_v)), 'voxel_mm': args.voxel_mm, 'confidence': {'mean': float(conf_v.mean()) if len(conf_v) else None, 'median': float(np.median(conf_v)) if len(conf_v) else None, 'p95': float(np.percentile(conf_v, 95)) if len(conf_v) else None}, 'support': {'mean': float(support_v.mean()) if len(support_v) else None, 'median': float(np.median(support_v)) if len(support_v) else None, 'p95': float(np.percentile(support_v, 95)) if len(support_v) else None}, 'inference_seconds': infer_seconds, 'max_cuda_memory_gib': float(torch.cuda.max_memory_allocated() / 1024 ** 3), 'per_view': per_view, 'approximate_gt': audit, 'outputs': {'raw_ply': str(out / scene_text('mvsnet@SCAN_PAD@_train42_n9_raw.ply')), 'frozen_ply': str(out / scene_text('mvsnet@SCAN_PAD@_train42_n9_frozen.ply')), 'anchors_npz': str(out / 'anchors_frozen.npz'), 'depth_sheet': str(out / 'previews/depth_contact_sheet.png'), 'cloud_preview': str(out / 'previews/cloud_preview.png')}}
    assert result['heldout_used_for_geometry'] == []
    (out / 'RUN_RESULT.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    print(scene_text('MONOMVSNET @SCENE_UPPER@ TRAIN42 N9: COMPLETE'), flush=True)
if __name__ == '__main__':
    main()
