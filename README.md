# Vesuvius December 2026 Progress Prize — ink-scout + ink-3d

CPU-only tools for the Vesuvius Challenge: triage of 2D ink predictions and
3D ink detection on CT volumes. No GPU, no `vc_reader`.

- Public site: https://vesuvius-prize-2026.surge.sh/
- [`ink-scout/`](ink-scout) — interpretable tile ranker for 2D ink predictions
- [`ink-3d/`](ink-3d) — the `stos` 25.57M 3D U-Net on CPU
- [`docs/`](docs) — the published site (GitHub Pages)

## Results

| experiment | metric |
|---|---|
| ink-scout triage, 42 PHerc1667 1 cm tiles | AUC 0.783, P@5 0.8, P@10 0.5, 2.9x ink enrichment |
| ink-3d `stos` CPU, PHerc1667 2000x2000 | pixel AUC 0.708, tile AUC 0.728 |
| published 2D prediction, same region (in-sample) | pixel AUC 0.939, tile AUC 0.919 |
| z-slice ensemble, held-out right half | 0.714 -> **0.739** |

## Run

```bash
python3 -m ink3d.infer --bbox ... --out prob.npy
python3 -m ink3d.evaluate --prob prob.npy --labels labels.npy
python3 -m ink3d.ensemble --prob prob.npy --labels labels.npy --label-bbox ...
```

## License

MIT.
