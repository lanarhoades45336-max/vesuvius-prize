"""Real-data validation of ink-scout on PHerc1667 ground-truth ink labels.

The 2.399 um prediction and the level-0 ``inklabels.zarr`` are downloaded from
the public Vesuvius S3 bucket, cropped to the labeled bounding box, downsampled
by 8, tiled at 1 cm, ranked with ``ink_scout.rank.rank_tiles`` and scored
against the labels (AUC, precision@k, ink enrichment).

Usage:
    python scripts/validate_ph1667.py --out results/ph1667_validation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ink_scout.rank import rank_tiles

S3 = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
SEG = "PHerc1667/segments/20240304141531-w013_20240304141531_flatboi"
PRED_URL = (
    f"{S3}/{SEG}/ink-detection/"
    "PHerc1667-20240304141531-2.399um-0.22m-78keV-volume-20251217075048-"
    "20260417190342-new_canon_autoresearch_recipe-tile256-stride128.tif"
)
LABEL_URL = f"{S3}/{SEG}/ink-labels/2.399um-volume-20251217075048/20260918/inklabels.zarr"
LABEL_PARTS = ("zarr.json", "0/zarr.json", "0/c/0/0")
BBOX = (2971, 29323, 2175, 31952)  # y0, y1, x0, x1 of the labeled region
DOWN = 8
TILE_CM = 1.0
VOXEL_UM = 2.399


def fetch(url: str, path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)
    return path


def load_labels(root: Path) -> np.ndarray:
    for rel in LABEL_PARTS:
        fetch(f"{LABEL_URL}/{rel}", root / rel)
    import zarr

    return zarr.open(str(root / "0"), mode="r")[:]


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    gt = sum(1 for a in pos for b in neg if a > b)
    eq = sum(1 for a in pos for b in neg if a == b)
    return (gt + 0.5 * eq) / (len(pos) * len(neg))


def contact_sheet(pred: np.ndarray, lab: np.ndarray, rows: list[dict], out: Path, top: int = 5) -> None:
    thumb = 256
    sheet = Image.new("L", (top * thumb, 2 * (thumb + 24)), 0)
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows[:top]):
        y, x, t = row["y"], row["x"], row["tile_px"]
        p = Image.fromarray(pred[y:y + t, x:x + t]).resize((thumb, thumb), Image.LANCZOS)
        p = ImageOps.autocontrast(p, cutoff=1)
        l = Image.fromarray(((lab[y:y + t, x:x + t] > 0) * 255).astype(np.uint8)).resize(
            (thumb, thumb), Image.NEAREST
        )
        sheet.paste(p, (i * thumb, 0))
        sheet.paste(l, (i * thumb, thumb + 24))
        draw.text(
            (i * thumb + 2, thumb + 5),
            f"#{i + 1} score={row['score']:.2f} ink={row['label_ink'] * 100:.1f}%",
            fill=255,
        )
    sheet.save(out)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=".cache", help="download cache directory")
    parser.add_argument("--prediction", default=None, help="local prediction TIF")
    parser.add_argument("--labels", default=None, help="local inklabels.zarr directory")
    parser.add_argument("--out", default="results/ph1667_validation.json")
    parser.add_argument("--sheet", default="docs/ph1667_top_tiles.png")
    args = parser.parse_args()

    cache = Path(args.cache)
    pred_path = Path(args.prediction) if args.prediction else fetch(PRED_URL, cache / "ph1667_pred.tif")
    lab_root = Path(args.labels) if args.labels else cache / "inklabels.zarr"

    Image.MAX_IMAGE_PIXELS = None
    arr = np.asarray(Image.open(pred_path))
    labels = load_labels(lab_root)

    y0, y1, x0, x1 = BBOX
    pred = arr[y0:y1, x0:x1][::DOWN, ::DOWN]
    lab = labels[y0:y1, x0:x1][::DOWN, ::DOWN]

    tile_px = int(round(TILE_CM * 10_000.0 / (VOXEL_UM * DOWN)))
    rows = rank_tiles(pred.astype(np.float32) / 255.0, tile_px=tile_px)
    for row in rows:
        y, x, t = row["y"], row["x"], row["tile_px"]
        row["label_ink"] = float((lab[y:y + t, x:x + t] > 0).mean())

    pos = [r["score"] for r in rows if r["label_ink"] > 0.01]
    neg = [r["score"] for r in rows if r["label_ink"] <= 0.01]
    report = {
        "scroll": "PHerc1667 w013",
        "voxel_um": VOXEL_UM,
        "downsample": DOWN,
        "tile_cm": TILE_CM,
        "tile_px": tile_px,
        "bbox_y0_y1_x0_x1": list(BBOX),
        "n_tiles": len(rows),
        "n_positive": len(pos),
        "n_negative": len(neg),
        "auc": auc(pos, neg),
        "precision@5": float(np.mean([r["label_ink"] > 0.01 for r in rows[:5]])),
        "precision@10": float(np.mean([r["label_ink"] > 0.01 for r in rows[:10]])),
        "mean_ink_top5": float(np.mean([r["label_ink"] for r in rows[:5]])),
        "mean_ink_all": float(np.mean([r["label_ink"] for r in rows])),
        "tiles": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    sheet = Path(args.sheet)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    contact_sheet(pred, lab, rows, sheet)
    print(json.dumps({k: report[k] for k in ("n_tiles", "n_positive", "auc", "precision@5", "precision@10", "mean_ink_top5", "mean_ink_all")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
