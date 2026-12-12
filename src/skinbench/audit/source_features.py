"""E1 leakage audit, level 4: acquisition cues for the source-only negative-control model.

These features describe how an image was captured, not the lesion. If a classifier on them alone
predicts the label (or the cohort) well above chance, the benchmark contains a shortcut.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

SOURCE_FEATURES = [
    "width", "height", "aspect", "megapixels", "file_kb",
    "corner_dark_frac",            # vignetting / circular dermoscope field
    "border_mean", "centre_mean", "border_centre_ratio",
    "mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b",
]


def source_features(path: str | Path, border_frac: float = 0.08, dark_thr: int = 30) -> dict[str, float]:
    p = Path(path)
    with Image.open(p) as im:
        w, h = im.size
        x = np.asarray(im.convert("RGB").resize((256, 256)), dtype=np.float32)
    gray = x.mean(axis=2)
    b = max(1, int(256 * border_frac))
    border = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(), gray[:, :b].ravel(), gray[:, -b:].ravel()])
    centre = gray[64:192, 64:192]
    corners = np.concatenate([gray[:b, :b].ravel(), gray[:b, -b:].ravel(), gray[-b:, :b].ravel(), gray[-b:, -b:].ravel()])
    return {
        "width": w, "height": h, "aspect": w / h, "megapixels": w * h / 1e6,
        "file_kb": p.stat().st_size / 1024,
        "corner_dark_frac": float((corners < dark_thr).mean()),
        "border_mean": float(border.mean()), "centre_mean": float(centre.mean()),
        "border_centre_ratio": float(border.mean() / (centre.mean() + 1e-6)),
        **{f"mean_{c}": float(x[..., i].mean()) for i, c in enumerate("rgb")},
        **{f"std_{c}": float(x[..., i].std()) for i, c in enumerate("rgb")},
    }
