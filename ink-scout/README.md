# ink-scout

Rank candidate ink regions in a Vesuvius `tifxyz` segment using the published ink predictions.

`ink-scout` is a small, CPU-only tool for the **First Letters** problem: given a segment
with `ink-detection/*.tif` predictions, it tiles the flattened surface, scores each tile
with interpretable stroke/text features, and produces a ranked contact sheet for human
review. It does not train a model and does not need a GPU.

## Install

```bash
pip install -e .
```

## Usage

```bash
python -m ink_scout /path/to/segment --out out --tile-cm 1.0 --top 20
```

The segment directory must contain `ink-detection/*.tif` and may contain `meta.json`.
The voxel size is parsed from the prediction filename (e.g. `8.64um`) or can be
overridden with `--voxel-um`.

Outputs:

- `out/contact_sheet.png` — top tiles, contrast-enhanced, labelled with score and grid position.
- `out/report.json` — every tile with its features and score.

## Features

Each tile is scored from:

- `ridge` — Frangi vesselness (stroke-like tubular response).
- `skel_frac` — skeleton density of the thresholded ink mask.
- `coherence` — structure-tensor orientation coherence (text strokes share an orientation).
- `periodicity` — periodicity of the horizontal ink projection (text lines).
- `ink_frac` — penalised when extreme (avoids blank or saturated tiles).

Scores are z-scored across the tiles of one segment, so the ranking is relative to
that segment.

## Validation

```bash
pytest -q
python scripts/benchmark_synthetic.py
python scripts/validate_ph1667.py
```

- Unit test + synthetic sanity benchmark: **AUC 0.929** (100 text-like vs 100 noise
  tiles, `results/synthetic_benchmark.json`).
- **Real-data validation on PHerc1667 ground truth** (`results/ph1667_validation.json`):
  the 2.399 µm prediction is cropped to the labeled region, downsampled 8×, tiled at
  1 cm and ranked against the level-0 `inklabels.zarr`. Over 42 tiles (12 with ink):
  **AUC 0.783**, **precision@5 0.8**, **precision@10 0.5**. Mean label ink is
  **6.04 % in the top 5 tiles vs 2.07 % over all tiles** (2.9× enrichment).
  The top-ranked tiles contain legible letter strokes (`docs/ph1667_top_tiles.png`:
  prediction on top, ground-truth ink mask below).

## Limitations

This is a screening aid, not a reader. It ranks regions for a human or a downstream
OCR/ink model; it does not claim that a high score is legible text.

## License

MIT.
