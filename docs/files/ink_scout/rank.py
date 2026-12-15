from __future__ import annotations

import numpy as np
from PIL import Image

from .features import tile_features

FEATURE_KEYS = ("ink_frac", "ridge", "skel_frac", "ncomp", "comp_med", "coherence", "periodicity")
WEIGHTS = {
    "ridge": 0.30,
    "comp_med": 0.20,
    "coherence": 0.20,
    "periodicity": 0.15,
    "ink_frac": -0.10,
    "skel_frac": 0.05,
}


def rank_tiles(img: np.ndarray, tile_px: int, feature_px: int = 256) -> list[dict]:
    """Score every non-overlapping tile and return them sorted by score."""
    h, w = img.shape
    rows: list[dict] = []
    for y in range(0, h - tile_px + 1, tile_px):
        for x in range(0, w - tile_px + 1, tile_px):
            tile = img[y:y + tile_px, x:x + tile_px]
            small = np.asarray(
                Image.fromarray((tile * 255).astype(np.uint8)).resize((feature_px, feature_px), Image.BILINEAR),
                dtype=np.float32,
            ) / 255.0
            row = tile_features(small)
            row.update(y=y, x=x, tile_px=tile_px)
            rows.append(row)

    values = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in FEATURE_KEYS}
    z = {k: (values[k] - values[k].mean()) / (values[k].std() + 1e-8) for k in FEATURE_KEYS}
    for i, row in enumerate(rows):
        row["score"] = float(sum(weight * z[k][i] for k, weight in WEIGHTS.items()))
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows
