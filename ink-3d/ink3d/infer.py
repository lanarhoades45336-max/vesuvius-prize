"""CPU inference for the stos 3D ink model without vc_reader.

Reimplements the windowing/stitching of vesuvius.ink_detection.stos.infer
for a local numpy CT volume.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, "/workspace/project/scrollprize-villa/vesuvius/src")
from vesuvius.ink_detection.stos.model import ink_logits, load_checkpoint


def gaussian_window_3d(side: int, reach_side: int, device: torch.device, output_stride: int = 1) -> torch.Tensor:
    sigma = side / 8.0
    centers = torch.arange(reach_side, dtype=torch.float32, device=device) * float(output_stride) + (output_stride - 1) / 2.0
    axis = centers - (side - 1) / 2.0
    g = torch.exp(-(axis**2) / (2.0 * sigma**2))
    return g[:, None, None] * g[None, :, None] * g[None, None, :]


def tile_starts(start: int, stop: int, span: int, step: int) -> list[int]:
    starts = list(range(start, max(start + 1, stop - span + 1), step))
    last = max(start, stop - span)
    if starts[-1] < last:
        starts.append(last)
    return starts


def shifted_field_logits(model, field_BCDHW: torch.Tensor) -> torch.Tensor:
    B, C, D, H, W = field_BCDHW.shape
    flat = field_BCDHW.permute(0, 2, 3, 4, 1).reshape(-1, C)
    logit = ink_logits(model.ink, flat).view(B, D, H, W)
    stride = model.config.field_stride
    if stride == 1:
        return logit
    a = (stride - 1) / (2.0 * stride)
    b = 1.0 - a
    out = b * logit[:, :-1] + a * logit[:, 1:]
    out = b * out[:, :, :-1] + a * out[:, :, 1:]
    out = b * out[:, :, :, :-1] + a * out[:, :, :, 1:]
    return out


def tta_logits(model, ct_VDHW: torch.Tensor, valid_VDHW: torch.Tensor, spacing_V: torch.Tensor) -> torch.Tensor:
    outs = []
    for fz in (0, 1):
        for fy in (0, 1):
            for fx in (0, 1):
                c, v = ct_VDHW, valid_VDHW
                if fz:
                    c, v = torch.flip(c, [1]), torch.flip(v, [1])
                if fy:
                    c, v = torch.flip(c, [2]), torch.flip(v, [2])
                if fx:
                    c, v = torch.flip(c, [3]), torch.flip(v, [3])
                logit = shifted_field_logits(model, model(c, v, spacing_V).float())
                if fx:
                    logit = torch.flip(logit, [3])
                if fy:
                    logit = torch.flip(logit, [2])
                if fz:
                    logit = torch.flip(logit, [1])
                outs.append(logit)
    return torch.stack(outs).mean(0)


def tile_validity(raw_DHW: torch.Tensor, tile: int = 8) -> torch.Tensor:
    D, H, W = raw_DHW.shape
    holds = raw_DHW.reshape(D, H // tile, tile, W // tile, tile).amax(dim=(2, 4)) != 0
    return holds.repeat_interleave(tile, dim=1).repeat_interleave(tile, dim=2)


def read_window(vol: np.ndarray, z0: int, y0: int, x0: int, side: int) -> np.ndarray:
    Z, H, W = vol.shape
    out = np.zeros((side, side, side), dtype=np.uint8)
    z1, y1, x1 = min(Z, z0 + side), min(H, y0 + side), min(W, x0 + side)
    out[: z1 - z0, : y1 - y0, : x1 - x0] = vol[z0:z1, y0:y1, x0:x1]
    return out


def infer_bbox(model, vol: np.ndarray, bbox, step: int, device: torch.device, spacing_um: float, log_every: int = 10, tta: bool = False):
    z0, y0, x0, z1, y1, x1 = bbox
    side = model.config.view_side
    stride = model.config.field_stride
    out_span = side // stride - 1
    if step % stride != 0 or step < stride or step > out_span * stride:
        raise ValueError(f"step {step} must be a multiple of {stride} in [{stride}, {out_span * stride}]")
    cz0, cy0, cx0 = z0 // stride, y0 // stride, x0 // stride
    cz1, cy1, cx1 = -(-z1 // stride), -(-y1 // stride), -(-x1 // stride)
    shape = (cz1 - cz0, cy1 - cy0, cx1 - cx0)
    step_c = step // stride
    starts_z = tile_starts(cz0, cz1, out_span, step_c)
    starts_y = tile_starts(cy0, cy1, out_span, step_c)
    starts_x = tile_starts(cx0, cx1, out_span, step_c)
    origins = [(sz, sy, sx) for sz in starts_z for sy in starts_y for sx in starts_x]
    total = np.zeros(shape, dtype=np.float32)
    weight = np.zeros(shape, dtype=np.float32)
    win = gaussian_window_3d(side, out_span, device, output_stride=stride).cpu().numpy()
    spacing = torch.tensor([spacing_um], dtype=torch.float32, device=device)
    t0 = time.time()
    with torch.no_grad():
        for i, (sz, sy, sx) in enumerate(origins):
            raw = torch.from_numpy(read_window(vol, sz * stride, sy * stride, sx * stride, side)).to(device)
            valid = tile_validity(raw)
            if not valid.any():
                continue
            ct = torch.where(valid, raw.float() / 255.0, 0.0)[None]
            if tta:
                logit = tta_logits(model, ct, valid[None], spacing).cpu().numpy()[0]
            else:
                logit = shifted_field_logits(model, model(ct, valid[None], spacing).float()).cpu().numpy()[0]
            lim = out_span * stride
            m = valid[:lim, :lim, :lim].reshape(out_span, stride, out_span, stride, out_span, stride).any(dim=(1, 3, 5)).cpu().numpy()
            oz0, oz1 = max(cz0, sz), min(cz1, sz + out_span)
            oy0, oy1 = max(cy0, sy), min(cy1, sy + out_span)
            ox0, ox1 = max(cx0, sx), min(cx1, sx + out_span)
            lz0, lz1 = oz0 - sz, oz1 - sz
            ly0, ly1 = oy0 - sy, oy1 - sy
            lx0, lx1 = ox0 - sx, ox1 - sx
            w = np.where(m[lz0:lz1, ly0:ly1, lx0:lx1], win[lz0:lz1, ly0:ly1, lx0:lx1], 0.0)
            total[oz0 - cz0:oz1 - cz0, oy0 - cy0:oy1 - cy0, ox0 - cx0:ox1 - cx0] += w * logit[lz0:lz1, ly0:ly1, lx0:lx1]
            weight[oz0 - cz0:oz1 - cz0, oy0 - cy0:oy1 - cy0, ox0 - cx0:ox1 - cx0] += w
            if (i + 1) % log_every == 0 or i + 1 == len(origins):
                print(f"  {i + 1}/{len(origins)} windows  {time.time() - t0:.1f}s", flush=True)
    prob = np.zeros(shape, dtype=np.float32)
    seen = weight > 0
    logits = np.clip(total[seen] / weight[seen], -40.0, 40.0)
    prob[seen] = 1.0 / (1.0 + np.exp(-logits))
    return prob


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume", required=True)
    parser.add_argument("--bbox", type=int, nargs=6, required=True)
    parser.add_argument("--step", type=int, default=64)
    parser.add_argument("--out", required=True)
    parser.add_argument("--spacing-um", type=float, default=2.399)
    parser.add_argument("--checkpoint", default="/tmp/stos.pt")
    parser.add_argument("--tta", action="store_true")
    args = parser.parse_args()
    vol = np.load(args.volume)
    model, _ = load_checkpoint(args.checkpoint, device="cpu")
    model.eval()
    prob = infer_bbox(model, vol, tuple(args.bbox), args.step, torch.device("cpu"), args.spacing_um, tta=args.tta)
    np.save(args.out, prob)
    print("saved", args.out, prob.shape, "range", float(prob.min()), float(prob.max()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
