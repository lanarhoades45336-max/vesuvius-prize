from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def save_contact_sheet(
    img: np.ndarray,
    rows: list[dict],
    out_path: str | Path,
    top: int = 20,
    thumb: int = 256,
    cols: int = 5,
) -> None:
    tiles = rows[:top]
    nrows = max(1, (len(tiles) + cols - 1) // cols)
    sheet = Image.new("L", (cols * thumb, nrows * (thumb + 22)), 0)
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(tiles):
        y, x, t = row["y"], row["x"], row["tile_px"]
        crop = Image.fromarray((img[y:y + t, x:x + t] * 255).astype(np.uint8))
        crop = ImageOps.autocontrast(crop, cutoff=1).resize((thumb, thumb), Image.LANCZOS)
        cx, cy = (i % cols) * thumb, (i // cols) * (thumb + 22)
        sheet.paste(crop, (cx, cy))
        draw.text((cx + 2, cy + thumb + 4), f"#{i + 1} score={row['score']:.2f} xy=({x},{y})", fill=255)
    sheet.save(out_path)
