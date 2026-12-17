from __future__ import annotations

import numpy as np
from PIL import Image


def resize_rgb_and_intrinsics(
    image: np.ndarray, K: np.ndarray, max_long_edge: int
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    scale = min(1.0, float(max_long_edge) / float(max(height, width)))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    if (new_width, new_height) != (width, height):
        image = np.asarray(
            Image.fromarray(image).resize(
                (new_width, new_height), Image.Resampling.LANCZOS
            ),
            dtype=np.uint8,
        )
    out_K = K.copy().astype(np.float64)
    out_K[0, :] *= new_width / float(width)
    out_K[1, :] *= new_height / float(height)
    return image, out_K

