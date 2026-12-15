"""Fine-tune the stos model with in-plane rotation augmentation."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch.nn import functional as F

from ink3d.infer import load_checkpoint, shifted_field_logits, tile_validity


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", default="/tmp/vol_4000_2500.npy")
    ap.add_argument("--labels", default="/tmp/labels/l2.npy")
    ap.add_argument("--checkpoint", default="/tmp/stos.pt")
    ap.add_argument("--out", default="/tmp/stos_rot.pt")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()

    vol = np.load(args.volume, mmap_mode="r")
    lab = (np.load(args.labels, mmap_mode="r")[4000:6000, 2500:4500] > 0)
    D, H, W = vol.shape
    ink = np.argwhere(lab[::4, ::4])
    print("ink centres", len(ink), "volume", vol.shape, flush=True)

    model, _ = load_checkpoint(args.checkpoint, device="cpu")
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(args.steps):
        i, j = ink[rng.integers(len(ink))]
        cy, cx = int(i * 4), int(j * 4)
        y0 = int(np.clip(cy - 64, 0, H - 128))
        x0 = int(np.clip(cx - 64, 0, W - 128))
        raw = np.zeros((128, 128, 128), np.uint8)
        d = min(D, 128)
        raw[:d] = vol[:d, y0:y0 + 128, x0:x0 + 128]
        lb = np.zeros((128, 128, 128), np.float32)
        lb[:d] = lab[y0:y0 + 128, x0:x0 + 128]
        k = int(rng.integers(4))
        raw = np.rot90(raw, k, axes=(1, 2)).copy()
        lb = np.rot90(lb, k, axes=(1, 2)).copy()
        rt = torch.from_numpy(raw)
        valid = tile_validity(rt)
        ct = torch.where(valid, rt.float() / 255.0, 0.0)[None]
        f = model(ct, valid[None], torch.tensor([2.399]))
        logit = shifted_field_logits(model, f.float())[0]
        l32 = F.avg_pool3d(torch.from_numpy(lb)[None, None], 4)[0, 0]
        l31 = (l32[:31, :31, :31] > 0.25).float()
        vm = F.avg_pool3d(valid.float()[None, None], 4)[0, 0][:31, :31, :31] > 0.99
        loss = (bce(logit, l31) * vm).sum() / (vm.sum() + 1e-6)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 25 == 0 or step == args.steps - 1:
            print(f"step {step} loss {float(loss):.4f} {time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
