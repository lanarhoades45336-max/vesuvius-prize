"""A/B: train the 3D ink model with projected vs z-snapped labels."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from ink3d.infer import infer_bbox, load_checkpoint, shifted_field_logits, tile_validity


def finetune(kind: str, vol, lab, zs, steps: int, out: str) -> None:
    model, _ = load_checkpoint("/tmp/stos.pt", device="cpu")
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-5)
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(0)
    D, H, W = vol.shape
    ink = np.argwhere(lab[:, :600][::4, ::4])
    yy, xx = np.meshgrid(np.arange(128), np.arange(128), indexing="ij")
    t0 = time.time()
    for step in range(steps):
        i, j = ink[rng.integers(len(ink))]
        cy, cx = int(i * 4), int(j * 4)
        y0 = int(np.clip(cy - 64, 0, H - 128))
        x0 = int(np.clip(cx - 64, 0, W - 128))
        raw = np.zeros((128, 128, 128), np.uint8)
        d = min(D, 128)
        raw[:d] = vol[:d, y0:y0 + 128, x0:x0 + 128]
        lb = np.zeros((128, 128, 128), np.float32)
        m = lab[y0:y0 + 128, x0:x0 + 128]
        if kind == "projected":
            lb[:d] = m
        else:
            zc = zs[y0:y0 + 128, x0:x0 + 128]
            for dz in range(-2, 3):
                zz = np.clip(zc + dz, 0, d - 1)
                lb[zz, yy, xx] = np.maximum(lb[zz, yy, xx], m)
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
        if step % 40 == 0 or step == steps - 1:
            print(kind, step, round(float(loss), 4), f"{time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), out)


def evaluate(ckpt: str, vol, lab_full, tiles, limit: int) -> dict:
    model, _ = load_checkpoint("/tmp/stos.pt", device="cpu")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    model.eval()
    aucs = []
    for line in tiles[:limit]:
        Y, X = (int(v) for v in line.split())
        y0, x0 = Y - 4000, X - 2500
        bbox = (0, y0, x0, 109, y0 + 256, x0 + 256)
        lab = (np.asarray(lab_full[Y:Y + 256, X:X + 256])[::4, ::4] > 0)
        p = infer_bbox(model, vol, bbox, 96, torch.device("cpu"), 2.399)
        aucs.append(float(roc_auc_score(lab.ravel(), p.max(0).ravel())))
    return {"aucs": [round(a, 3) for a in aucs], "mean": round(float(np.mean(aucs)), 4)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--tiles", type=int, default=6)
    args = ap.parse_args()
    vol = np.load("/tmp/vol_4000_2500.npy")
    lab_full = np.load("/tmp/labels/l2.npy", mmap_mode="r")
    lab = (np.asarray(lab_full[4000:6000, 2500:4500]) > 0)
    zs = np.load("/tmp/zsurf.npy")
    tiles = [l for l in open("/tmp/tiles16.txt").read().splitlines() if l.strip()]
    out = {}
    for kind in ("projected", "snapped"):
        ck = f"/tmp/stos_{kind}.pt"
        finetune(kind, vol, lab, zs, args.steps, ck)
        out[kind] = evaluate(ck, vol, lab_full, tiles, args.tiles)
        print(kind, out[kind], flush=True)
    out["delta"] = round(out["snapped"]["mean"] - out["projected"]["mean"], 4)
    json.dump(out, open("results/ph1667_label_snap_ab.json", "w"), indent=2)
    print("DELTA", out["delta"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
