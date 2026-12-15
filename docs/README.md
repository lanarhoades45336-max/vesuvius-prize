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
```

The synthetic sanity benchmark (100 text-like vs 100 noise tiles) reaches **AUC 0.929**
(`results/synthetic_benchmark.json`). This validates the feature design; it is not a
claim about real scrolls.

## Limitations

This is a screening aid, not a reader. It ranks regions for a human or a downstream
OCR/ink model; it does not claim that a high score is legible text.

## License

MIT.
