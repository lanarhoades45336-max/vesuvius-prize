from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io import load_predictions
from .rank import rank_tiles
from .report import save_contact_sheet


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ink-scout",
        description="Rank candidate ink regions in a tifxyz segment using published ink predictions.",
    )
    parser.add_argument("segment_dir", help="tifxyz segment directory containing ink-detection/*.tif and meta.json")
    parser.add_argument("--out", default="ink_scout_out", help="output directory (default: ink_scout_out)")
    parser.add_argument("--tile-cm", type=float, default=1.0, help="tile side in centimetres (default: 1.0)")
    parser.add_argument("--top", type=int, default=20, help="tiles shown in the contact sheet (default: 20)")
    parser.add_argument(
        "--voxel-um",
        type=float,
        default=None,
        help="voxel size in micrometres (default: parsed from the prediction filename, else 8.64)",
    )
    args = parser.parse_args(argv)

    img, names, meta, parsed_voxel = load_predictions(args.segment_dir)
    voxel_um = args.voxel_um or parsed_voxel or 8.64
    tile_px = int(round(args.tile_cm * 10_000.0 / voxel_um))
    tile_px = max(64, min(tile_px, min(img.shape)))

    rows = rank_tiles(img, tile_px)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "segment_dir": str(Path(args.segment_dir).resolve()),
        "predictions": names,
        "meta": meta,
        "voxel_um": voxel_um,
        "tile_px": tile_px,
        "image_shape": list(img.shape),
        "tiles": rows,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    save_contact_sheet(img, rows, out / "contact_sheet.png", top=args.top)
    print(f"{len(rows)} tiles -> {out / 'contact_sheet.png'} and {out / 'report.json'}")
    return 0
