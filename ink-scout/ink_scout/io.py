from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def parse_voxel_um(name: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)um", name)
    return float(match.group(1)) if match else None


def load_predictions(segment_dir: str | Path) -> tuple[np.ndarray, list[str], dict, float | None]:
    """Load and average every ink prediction in ``<segment>/ink-detection/*.tif``.

    Returns the ensemble image in [0, 1], prediction names, the segment
    ``meta.json`` and the voxel size parsed from the filenames when present.
    """
    seg = Path(segment_dir)
    pred_dir = seg / "ink-detection"
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"no ink-detection directory in {seg}")
    files = sorted(pred_dir.glob("*.tif"))
    if not files:
        raise FileNotFoundError(f"no .tif predictions in {pred_dir}")

    images: list[np.ndarray] = []
    names: list[str] = []
    for path in files:
        images.append(np.asarray(Image.open(path).convert("L"), dtype=np.float32))
        names.append(path.stem)

    shape = min((im.shape for im in images), key=lambda s: s[0] * s[1])
    kept = [(im, name) for im, name in zip(images, names) if im.shape == shape]
    stack = np.stack([im for im, _ in kept], axis=0)
    lo, hi = np.percentile(stack, [0.5, 99.5])
    stack = np.clip((stack - lo) / (hi - lo + 1e-8), 0.0, 1.0)
    ensemble = stack.mean(axis=0)

    meta: dict = {}
    meta_path = seg / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())

    voxel_um = next((v for v in (parse_voxel_um(n) for n in names) if v), None)
    return ensemble, names, meta, voxel_um
