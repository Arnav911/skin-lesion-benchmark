"""E1 leakage audit, level 4: acquisition cues for the source-only negative-control models (D-018).

Both feature sets describe how an image was captured, never the lesion itself. If a classifier on them
alone predicts malignancy (or the cohort) well above chance, the benchmark contains a shortcut that a
deep model could exploit.

  source_pixels  cues the deep models can actually see: computed on the same 224 px model input
                 (bicubic resize of the shorter side to 224, centre crop), from the outer ring and
                 corners only (the lesion is centred, so the central region is never read).
  source_file    file-level cues: original width/height, aspect, megapixels, file size, JPEG bytes per
                 pixel. Models do not see these directly, but they correlate with resolution, blur and
                 compression, which models can see. ISIC 2020 was downloaded pre-resized to 256 px (D-010),
                 so its file cues partly reflect our download; reported with that caveat.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

RING_FRAC = 0.10      # outer ring width as a fraction of the side (22 px at 224)
DARK_THR = 30         # grey level below which a corner pixel counts as dark (vignette / dermoscope field)

SOURCE_PIXEL_FEATURES = [
    "ring_mean_r", "ring_mean_g", "ring_mean_b", "ring_std_r", "ring_std_g", "ring_std_b",
    "ring_mean_h", "ring_mean_s", "ring_mean_v",
    "corner_dark_frac", "corner_mean", "ring_dark_frac",
    "ring_edge_energy", "ring_hf_energy",           # sharpness / noise / compression in the ring
    "ring_top_bottom_diff", "ring_left_right_diff",  # uneven illumination
]
SOURCE_FILE_FEATURES = ["width", "height", "aspect", "log_megapixels", "log_file_kb", "bytes_per_pixel", "is_png"]


def model_input(im: Image.Image, size: int = 224) -> np.ndarray:
    """Same geometry as the backbone transform (D-013): shorter side to `size` (bicubic), centre crop."""
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((left, top, left + size, top + size)), dtype=np.float32)


def ring_mask(size: int, frac: float = RING_FRAC) -> np.ndarray:
    b = max(1, int(size * frac))
    m = np.zeros((size, size), dtype=bool)
    m[:b], m[-b:], m[:, :b], m[:, -b:] = True, True, True, True
    return m


def corner_mask(size: int, frac: float = RING_FRAC) -> np.ndarray:
    b = max(1, int(size * frac))
    m = np.zeros((size, size), dtype=bool)
    m[:b, :b], m[:b, -b:], m[-b:, :b], m[-b:, -b:] = True, True, True, True
    return m


def pixel_cues(x: np.ndarray) -> np.ndarray:
    """Lesion-free cues from an RGB float array (size x size x 3, 0-255). Reads only the ring and corners."""
    n = x.shape[0]
    ring, corner = ring_mask(n), corner_mask(n)
    gray = x.mean(axis=2)
    hsv = np.asarray(Image.fromarray(x.astype(np.uint8)).convert("HSV"), dtype=np.float32)
    lap = np.abs(4 * gray[1:-1, 1:-1] - gray[:-2, 1:-1] - gray[2:, 1:-1] - gray[1:-1, :-2] - gray[1:-1, 2:])
    gx, gy = np.abs(np.diff(gray, axis=1))[1:-1, :-1], np.abs(np.diff(gray, axis=0))[:-1, 1:-1]
    inner_ring = ring[1:-1, 1:-1]
    b = max(1, int(n * RING_FRAC))
    rv = x[ring]
    return np.array([
        *rv.mean(0), *rv.std(0),
        *hsv[ring].mean(0),
        (gray[corner] < DARK_THR).mean(), gray[corner].mean(), (gray[ring] < DARK_THR).mean(),
        (gx + gy)[inner_ring].mean(), lap[inner_ring].mean(),
        gray[:b].mean() - gray[-b:].mean(), gray[:, :b].mean() - gray[:, -b:].mean(),
    ], dtype=np.float32)


def source_pixel_features(path: str | Path, image_size: int = 224) -> np.ndarray:
    with Image.open(path) as im:
        return pixel_cues(model_input(im, image_size))


def source_file_features(path: str | Path) -> np.ndarray:
    p = Path(path)
    with Image.open(p) as im:
        w, h = im.size
        fmt = (im.format or "").upper()
    kb = p.stat().st_size / 1024
    return np.array([w, h, w / h, np.log(w * h / 1e6), np.log(kb), kb * 1024 / (w * h), float(fmt == "PNG")],
                    dtype=np.float32)
