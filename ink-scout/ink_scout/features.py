from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import frangi, threshold_otsu
from skimage.measure import label
from skimage.morphology import skeletonize


def tile_features(img: np.ndarray) -> dict[str, float]:
    """Compute interpretable ink/letter-likeness features for one tile."""
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, [1, 99])
    x = np.clip((x - lo) / (hi - lo + 1e-8), 0.0, 1.0)

    try:
        thr = float(threshold_otsu(x))
    except ValueError:
        thr = 0.5
    mask = x > thr

    ridges = frangi(x, sigmas=(1, 2, 3), black_ridges=False)
    skel = skeletonize(mask)

    lab = label(mask)
    sizes = np.bincount(lab.ravel())[1:]
    ncomp = int(lab.max())
    comp_med = float(np.median(sizes)) if sizes.size else 0.0

    gx = ndi.sobel(x, axis=1)
    gy = ndi.sobel(x, axis=0)
    jxx = ndi.gaussian_filter(gx * gx, 2.0)
    jyy = ndi.gaussian_filter(gy * gy, 2.0)
    jxy = ndi.gaussian_filter(gx * gy, 2.0)
    coherence = float(np.mean(np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy ** 2) / (jxx + jyy + 1e-8)))

    profile = mask.mean(axis=1)
    profile = profile - profile.mean()
    spectrum = np.abs(np.fft.rfft(profile))
    band = spectrum[5:max(6, spectrum.size // 4)]
    periodicity = float(band.max() / (spectrum.sum() + 1e-8)) if band.size else 0.0

    return {
        "ink_frac": float(mask.mean()),
        "ridge": float(np.mean(ridges)),
        "skel_frac": float(skel.mean()),
        "ncomp": ncomp,
        "comp_med": comp_med,
        "coherence": coherence,
        "periodicity": periodicity,
    }
