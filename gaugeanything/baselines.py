"""Classical crack segmentation baselines — the reference for Gauge-Bench.

Baseline-ladder principle (GAP_ANALYSIS §4): deep learning is meaningless if it
can't beat 50 years of domain knowledge (local thresholding, vesselness filters).
Establish these baselines before evaluating SAM3.

Common interface: fn(gray uint8 [H,W]) -> bool mask [H,W]
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _to_gray(image: np.ndarray) -> np.ndarray:
    g = image if image.ndim == 2 else image.mean(axis=2)
    return g.astype(np.uint8) if g.dtype != np.uint8 else g


def _clean(mask: np.ndarray, min_size: int = 64) -> np.ndarray:
    """Remove small noise components."""
    labeled, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, labeled, range(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_size
    return keep[labeled]


def seg_otsu(image: np.ndarray) -> np.ndarray:
    """Global Otsu — the simplest baseline."""
    from skimage.filters import threshold_otsu
    g = _to_gray(image)
    return _clean(g <= threshold_otsu(g))


def seg_adaptive(image: np.ndarray, block: int = 51, c: int = 10) -> np.ndarray:
    """Local-mean threshold — a classic technique robust to lighting variation."""
    g = _to_gray(image).astype(np.float32)
    local_mean = ndimage.uniform_filter(g, block)
    return _clean(g < local_mean - c)


def seg_frangi(image: np.ndarray, sigmas=(1, 2, 3, 4)) -> np.ndarray:
    """Frangi vesselness — a filter dedicated to thin tubular structures, part of
    the classic SOTA family for cracks. Cracks are dark ridges, so the input is inverted."""
    from skimage.filters import frangi, threshold_otsu
    g = _to_gray(image).astype(np.float32) / 255.0
    resp = frangi(1.0 - g, sigmas=sigmas, black_ridges=False)
    if resp.max() <= 0:
        return np.zeros_like(g, bool)
    resp = resp / resp.max()
    return _clean(resp > max(threshold_otsu(resp), 0.05))


def seg_blackhat(image: np.ndarray, size: int = 15) -> np.ndarray:
    """Morphological black-hat — highlights thin structures darker than the background."""
    from skimage.filters import threshold_otsu
    from skimage.morphology import black_tophat, disk
    g = _to_gray(image)
    resp = black_tophat(g, disk(size))
    if resp.max() == 0:
        return np.zeros_like(g, bool)
    return _clean(resp > threshold_otsu(resp))


BASELINES = {
    "otsu": seg_otsu,
    "adaptive": seg_adaptive,
    "frangi": seg_frangi,
    "blackhat": seg_blackhat,
}
