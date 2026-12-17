from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import cv2
import numpy as np
import torch
from PIL import Image

HELDOUT_IDS = [0, 8, 16, 24, 32, 40, 48]
TRAIN_IDS = [i for i in range(49) if i not in HELDOUT_IDS]


@dataclass
class View:
    view_id: int
    name: str
    image: torch.Tensor  # (3,H,W), float32 CPU
    mask: torch.Tensor   # (H,W), float32 CPU
    K: torch.Tensor      # (3,3), float32 CPU
    R: torch.Tensor      # world -> camera
    t: torch.Tensor
    H: int
    W: int

    @property
    def center(self) -> torch.Tensor:
        # Exact centre of x_cam = R x_world + t.  The common shortcut
        # -R.T @ t assumes an exactly orthonormal R; text DTU cameras are
        # slightly rounded, so solve the defining linear system instead.
        return torch.linalg.solve(
            self.R.to(torch.float64), -self.t.to(torch.float64)
        ).to(dtype=self.R.dtype)


@dataclass
class Scene:
    views: dict[int, View]
    train_ids: list[int]
    test_ids: list[int]
    pair_path: Path
    prepared_scan: Path
    work_scale: float


def read_pair_file(path: Path) -> list[tuple[int, list[int]]]:
    lines = [line.strip() for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"Empty pair file: {path}")
    count = int(lines[0])
    cursor = 1
    rows: list[tuple[int, list[int]]] = []
    for _ in range(count):
        if cursor + 1 >= len(lines):
            raise RuntimeError(f"Truncated pair file: {path}")
        ref = int(lines[cursor]); cursor += 1
        fields = lines[cursor].split(); cursor += 1
        n = int(fields[0])
        if len(fields) < 1 + 2 * n:
            raise RuntimeError(f"Malformed source row for reference {ref}")
        src = [int(fields[1 + 2 * j]) for j in range(n)]
        rows.append((ref, src))
    if cursor != len(lines):
        raise RuntimeError(f"Unexpected trailing content in pair file: {path}")
    return rows


def read_cam_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = [line.strip() for line in path.read_text(encoding="utf8").splitlines()]
    try:
        ext_i = lines.index("extrinsic")
        int_i = lines.index("intrinsic")
    except ValueError as exc:
        raise RuntimeError(f"Unexpected camera format: {path}") from exc
    E = np.fromstring(" ".join(lines[ext_i + 1:ext_i + 5]), sep=" ", dtype=np.float64).reshape(4, 4)
    K = np.fromstring(" ".join(lines[int_i + 1:int_i + 4]), sep=" ", dtype=np.float64).reshape(3, 3)
    return K, E


def _numeric_id(path: Path) -> int | None:
    matches = re.findall(r"\d+", path.stem)
    return int(matches[-1]) if matches else None


def _find_mask(mask_dir: Path, view_id: int) -> Path:
    candidates = [p for p in mask_dir.iterdir() if p.is_file() and _numeric_id(p) == view_id]
    if not candidates:
        raise FileNotFoundError(f"No object mask for view {view_id} in {mask_dir}")
    candidates.sort(key=lambda p: (len(p.name), p.name))
    return candidates[0]


def _resize_like_monomvs(image: np.ndarray, K_file: np.ndarray,
                         max_w: int = 1152, max_h: int = 832,
                         base: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return the full-resolution camera used by MonoMVSNet's final depth.

    ``general_eval_vit`` first divides the file intrinsics by four to create its
    stage-2 camera, applies the image-resize factors, and then constructs the
    stage-4 camera by multiplying the first two rows by four.  MonoMVSNet saves
    the final depth maps, output RGB images, and fusion cameras at stage 4.

    The previous GaugeLock loader stopped at stage 2 while keeping the stage-4
    image size.  Its focal lengths and principal point were therefore exactly
    four times too small.  Here we reproduce the complete stage-4 sequence.
    """
    h, w = image.shape[:2]
    K = K_file.copy().astype(np.float64)

    # Mirror the official loader's stage-2 construction.
    K[:2, :] /= 4.0
    if h > max_h or w > max_w:
        new_w = int((max_w / w * w) // base * base)
        new_h = int((max_h / h * h) // base * base)
    else:
        new_w = int(w // base * base)
        new_h = int(h // base * base)
    if new_w <= 0 or new_h <= 0:
        raise RuntimeError("Invalid MonoMVSNet resize")
    sx = new_w / float(w)
    sy = new_h / float(h)
    K[0, :] *= sx
    K[1, :] *= sy

    # MonoMVSNet's final output and saved camera are stage 4.
    K[:2, :] *= 4.0

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized, K


def _read_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def _read_mask(path: Path, size_wh: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    if (mask.shape[1], mask.shape[0]) != size_wh:
        mask = cv2.resize(mask, size_wh, interpolation=cv2.INTER_NEAREST)
    return mask > 127


def load_scene(prepared_scan: str | Path, *, downscale: int = 2,
               max_w: int = 1152, max_h: int = 832,
               require_restricted_pair: bool = True) -> Scene:
    prepared_scan = Path(prepared_scan).resolve()
    pair_path = prepared_scan / "pair.txt"
    images_dir = prepared_scan / "images"
    cams_dir = prepared_scan / "cams"
    masks_dir = prepared_scan / "object_masks"
    for path in (pair_path, images_dir, cams_dir, masks_dir):
        if not path.exists():
            raise FileNotFoundError(path)

    pair_rows = read_pair_file(pair_path)
    refs = [ref for ref, _ in pair_rows]
    sources = [src for _, row in pair_rows for src in row]
    if require_restricted_pair:
        if refs != TRAIN_IDS:
            raise RuntimeError(f"Restricted pair references differ from expected 42/7 split: {refs}")
        leakage = sorted(set(refs + sources).intersection(HELDOUT_IDS))
        if leakage:
            raise RuntimeError(f"Held-out view leakage in geometry pair file: {leakage}")
        if min(len(row) for _, row in pair_rows) < 8:
            raise RuntimeError("Each restricted reference must have at least eight sources")

    if int(downscale) != downscale or downscale < 1:
        raise ValueError("downscale must be a positive integer")
    downscale = int(downscale)

    views: dict[int, View] = {}
    for view_id in range(49):
        img_path = images_dir / f"{view_id:08d}.jpg"
        if not img_path.exists():
            alternatives = sorted(images_dir.glob(f"{view_id:08d}.*"))
            if not alternatives:
                raise FileNotFoundError(img_path)
            img_path = alternatives[0]
        cam_path = cams_dir / f"{view_id:08d}_cam.txt"
        if not cam_path.exists():
            raise FileNotFoundError(cam_path)
        mask_path = _find_mask(masks_dir, view_id)

        image0 = _read_image(img_path)
        K_file, E = read_cam_file(cam_path)
        image, K = _resize_like_monomvs(image0, K_file, max_w=max_w, max_h=max_h)
        if downscale > 1:
            h, w = image.shape[:2]
            new_w, new_h = w // downscale, h // downscale
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            K[0, :] /= downscale
            K[1, :] /= downscale
        H, W = image.shape[:2]
        mask = _read_mask(mask_path, (W, H)).astype(np.float32)
        image_f = image.astype(np.float32) / 255.0
        # DTU object images use a white background; explicitly compose with the
        # object mask so evaluation and alpha supervision share one convention.
        image_f = image_f * mask[..., None] + (1.0 - mask[..., None])
        views[view_id] = View(
            view_id=view_id,
            name=f"{view_id:08d}",
            image=torch.from_numpy(image_f).permute(2, 0, 1).contiguous(),
            mask=torch.from_numpy(mask).contiguous(),
            K=torch.from_numpy(K.astype(np.float32)),
            R=torch.from_numpy(E[:3, :3].astype(np.float32)),
            t=torch.from_numpy(E[:3, 3].astype(np.float32)),
            H=H,
            W=W,
        )

    return Scene(
        views=views,
        train_ids=TRAIN_IDS.copy(),
        test_ids=HELDOUT_IDS.copy(),
        pair_path=pair_path,
        prepared_scan=prepared_scan,
        work_scale=1.0 / downscale,
    )


def compose_target(view: View, device: torch.device,
                   background: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> tuple[torch.Tensor, torch.Tensor]:
    image = view.image.to(device=device, non_blocking=True)
    mask = view.mask.to(device=device, non_blocking=True)
    bg = torch.tensor(background, dtype=image.dtype, device=device).view(3, 1, 1)
    target = image * mask.unsqueeze(0) + bg * (1.0 - mask.unsqueeze(0))
    return target, mask
