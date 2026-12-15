"""Synthetic sanity benchmark: text-like tiles vs. noise tiles.

This is a sanity check for the feature design, not a claim about real scrolls.
Run from the repository root:

    python scripts/benchmark_synthetic.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_scout.features import tile_features
from ink_scout.rank import FEATURE_KEYS, WEIGHTS


def make_text(rng: np.random.Generator) -> np.ndarray:
    img = rng.normal(0.0, 0.02, (128, 128)).astype(np.float32)
    for _ in range(rng.integers(3, 7)):
        y = int(rng.integers(10, 110))
        thickness = int(rng.integers(2, 6))
        x0 = int(rng.integers(5, 40))
        x1 = int(rng.integers(80, 123))
        img[y:y + thickness, x0:x1] += float(rng.uniform(0.5, 1.0))
    return np.clip(img, 0.0, 1.0)


def make_noise(rng: np.random.Generator) -> np.ndarray:
    return np.clip(rng.normal(0.0, 0.15, (128, 128)), 0.0, 1.0).astype(np.float32)


def score_rows(rows: list[dict]) -> np.ndarray:
    values = {k: np.array([r[k] for r in rows], dtype=np.float64) for k in FEATURE_KEYS}
    z = {k: (values[k] - values[k].mean()) / (values[k].std() + 1e-8) for k in FEATURE_KEYS}
    return np.array([sum(w * z[k][i] for k, w in WEIGHTS.items()) for i in range(len(rows))])


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    gt = sum(1 for p in pos for n in neg if p > n)
    eq = sum(1 for p in pos for n in neg if p == n)
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def main() -> None:
    rng = np.random.default_rng(0)
    text = [tile_features(make_text(rng)) for _ in range(100)]
    noise = [tile_features(make_noise(rng)) for _ in range(100)]
    scores = score_rows(text + noise)
    pos, neg = scores[:100], scores[100:]
    result = {
        "n_per_class": 100,
        "auc": auc(pos, neg),
        "mean_text": float(pos.mean()),
        "mean_noise": float(neg.mean()),
    }
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "synthetic_benchmark.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
