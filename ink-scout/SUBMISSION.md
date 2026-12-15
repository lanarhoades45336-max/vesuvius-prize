# Progress Prize submission: ink-scout

## What it is

`ink-scout` is a CPU-only, MIT-licensed tool that ranks candidate ink regions in a
Vesuvius `tifxyz` segment using the published ink predictions. It targets the First
Letters workflow: given a segment with `ink-detection/*.tif`, it tiles the flattened
surface, scores each tile with interpretable stroke/text features, and produces a
ranked contact sheet for human review.

## Problem

First Letters requires 10 legible letters in a single 4 cm² area of a scroll where
nothing has been read. Teams can generate many predictions, but reviewing every tile
by eye does not scale. `ink-scout` prioritises the tiles most likely to contain
stroke-like, text-line-like structures.

## Method

- Load and ensemble every ink prediction in `<segment>/ink-detection/*.tif`.
- Tile the surface at a configurable physical size (default 1 cm).
- Compute per-tile features: Frangi ridge response, skeleton-to-mask ratio,
  structure-tensor coherence, horizontal projection periodicity, ink fraction and
  connected-component statistics.
- Z-score features across the segment and rank tiles with fixed weights.
- Emit `report.json` and a labelled contact sheet.

## Validation

- Unit test: synthetic text vs. noise.
- Synthetic benchmark: **AUC 0.929** (100 text-like vs. 100 noise tiles,
  `results/synthetic_benchmark.json`).
- **Real-data validation on PHerc1667 ground truth** (`results/ph1667_validation.json`):
  42 one-centimetre tiles over the labeled region, 12 containing ink. The ranker
  reaches **AUC 0.783**, **precision@5 0.8** and **precision@10 0.5**; mean label ink
  is **6.04 % in the top 5 tiles vs 2.07 % overall** (2.9× enrichment). The top-ranked
  tiles show legible letter strokes in the prediction and match the ground-truth mask
  (`docs/ph1667_top_tiles.png`).
- Real-data smoke tests on PHerc0800 (6 auto-grown segments, 4 published predictions)
  and the PHerc0139 title segment.

## Impact

- Gives First Letters workers a fast, dependency-light way to triage predictions.
- Runs on CPU; no GPU and no model download.
- Output is reproducible (fixed seeds, JSON report).

## Links

- Code: this repository.
- Results: `results/synthetic_benchmark.json`.
- License: MIT.
