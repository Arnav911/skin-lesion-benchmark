"""Non-deep colour/texture features for the matched baseline (D-012)."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

HSV_BINS = (8, 4, 4)


def handcrafted_features(path: str, image_size: int = 224) -> np.ndarray:
    """HSV colour histogram (128) + Lab mean/std (6) + gradient-magnitude histogram (16) + LBP-like
    texture histogram (16) on the same resized centre crop the deep models see. Fixed, nothing fitted."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        s = image_size / min(w, h)
        im = im.resize((max(image_size, round(w * s)), max(image_size, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - image_size) // 2, (h - image_size) // 2
        rgb = np.asarray(im.crop((l, t, l + image_size, t + image_size)))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, list(HSV_BINS), [0, 180, 0, 256, 0, 256]).ravel()
    hist /= hist.sum() + 1e-8
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    gh, _ = np.histogram(np.hypot(gx, gy), bins=16, range=(0, 512))
    c = gray[1:-1, 1:-1]
    code = np.zeros_like(c, dtype=np.uint8)
    for k, (dy, dx) in enumerate([(-1, 0), (0, 1), (1, 0), (0, -1)]):  # 4-neighbour binary pattern
        code |= ((gray[1 + dy:gray.shape[0] - 1 + dy, 1 + dx:gray.shape[1] - 1 + dx] >= c).astype(np.uint8) << k)
    lbp, _ = np.histogram(code, bins=16, range=(0, 16))
    return np.concatenate([
        hist, lab.mean(0) / 255, lab.std(0) / 255,
        gh / max(gh.sum(), 1), lbp / max(lbp.sum(), 1),
    ]).astype(np.float32)
