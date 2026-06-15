"""Multi-instance thin-structure metrology — the canonical API for "mask=WHERE, signal=WIDTH".

Conclusion of the E-loop ladder (2026-06-12): a scene may contain multiple cracks, and the
correct gauge output is not a single selection but **a measurement of every instance** (krkCMd
validation: recall 93%, width MAE 30.5μm / median 16.4μm — `experiments/krkcmd_multiinstance_eval.py`).

Pipeline:
  tiled SAM3("crack") → connected components (instances) → per-component skeleton path
  → at each measurement station along the path, a perpendicular raw-signal profile (snap-to-valley)
  → width estimator (default: minrun rule / recommended: profile CNN checkpoint) → per-instance width stats

Validation scope (honest): the absolute μm accuracy of the width estimator is validated in the
6400dpi scanner domain (krkCMd). At other resolutions/materials, use it after scale normalization and
report it together with gates and σ.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

SNAP = 80          # snap-to-valley radius (px)
N_PROFILE = 501    # profile length (same as the krkCMd convention)


@dataclass
class ThinInstance:
    """Measurement result for one thin-structure instance (e.g. a crack)."""
    path: dict          # {col: row} skeleton path
    stations: list      # [(col, row)] measurement stations
    widths_px: list     # per-station width (estimator output in px)
    meta: dict = field(default_factory=dict)

    def width_stats(self, scale: float = 1.0) -> dict:
        """scale: output unit conversion factor (e.g. μm/px or mm/px)."""
        w = np.asarray(self.widths_px, float) * scale
        if not len(w):
            return {"n": 0}
        return {"n": int(len(w)), "mean": float(w.mean()),
                "median": float(np.median(w)), "p95": float(np.percentile(w, 95)),
                "max": float(w.max())}


def width_minrun(profile: np.ndarray, accuracy: float = 5.0, px: float = 1.0) -> float:
    """local contiguous run width at the valley (deterministic default estimator, in px)."""
    c = int(np.argmin(profile))
    mask = profile <= float(profile[c] + accuracy)
    left = right = c
    while left > 0 and mask[left - 1]:
        left -= 1
    while right + 1 < mask.size and mask[right + 1]:
        right += 1
    return (right - left + 1) * px


def _tile_union_mask(gray: np.ndarray, prompt: str, ds: int, tile: int,
                     overlap: float, threshold: float) -> np.ndarray:
    from .segmenters import segment_sam3
    g8 = np.clip(gray / max(gray.max(), 1) * 255, 0, 255).astype(np.uint8)
    small = g8[::ds, ::ds]
    h, w = small.shape
    m = np.zeros(small.shape, bool)
    stride = max(1, int(tile * (1 - overlap)))
    xs = sorted({min(x, max(w - tile, 0)) for x in range(0, max(w - tile, 0) + stride, stride)})
    ys = sorted({min(y, max(h - tile, 0)) for y in range(0, max(h - tile, 0) + stride, stride)})
    for y0 in ys:
        for x0 in xs:
            crop = small[y0:y0 + tile, x0:x0 + tile]
            for inst in segment_sam3(np.stack([crop] * 3, -1), prompt, threshold=threshold):
                m[y0:y0 + tile, x0:x0 + tile] |= inst.mask
    return m


def measure_thin_instances(gray: np.ndarray, prompt: str = "crack", *,
                           width_fn: Callable[[np.ndarray], float] = width_minrun,
                           ds: int = 2, tile: int = 1024, overlap: float = 0.2,
                           threshold: float = 0.3, min_span_frac: float = 0.05,
                           station_step: int = 100,
                           profile_len: int = N_PROFILE) -> list[ThinInstance]:
    """Find every thin instance in a gray image and measure each one's signal-based width.

    width_fn: 501px profile → width (px). Default is the minrun rule; to use a profile CNN,
    wrap an `experiments/krkcmd_signal_width.build_1d_net` checkpoint and pass it in.
    """
    from scipy import ndimage
    from skimage.morphology import skeletonize

    H, W = gray.shape
    m = _tile_union_mask(gray, prompt, ds, tile, overlap, threshold)
    lab, n = ndimage.label(m)
    out: list[ThinInstance] = []
    for k in range(1, n + 1):
        comp = lab == k
        xs_k = np.nonzero(comp.any(0))[0]
        if not len(xs_k) or (xs_k[-1] - xs_k[0]) < min_span_frac * m.shape[1]:
            continue
        sk = skeletonize(comp)
        yy, xx = np.nonzero(sk)
        path: dict[int, list[int]] = {}
        for y, x in zip(yy, xx):
            path.setdefault(int(x) * ds, []).append(int(y) * ds)
        path_med = {c: int(np.median(v)) for c, v in path.items()}
        cols = sorted(path_med)
        stations, widths = [], []
        for c in cols[:: max(1, station_step // max(ds, 1))]:
            yh = path_med[c]
            lo = max(0, yh - SNAP); hi = min(H, yh + SNAP + 1)
            yc = lo + int(np.argmin(gray[lo:hi, c]))
            a = max(0, yc - profile_len // 2)
            p = gray[a: a + profile_len, c]
            if len(p) != profile_len:
                continue
            stations.append((c, yc))
            widths.append(float(width_fn(p)))
        if stations:
            out.append(ThinInstance(path=path_med, stations=stations,
                                    widths_px=widths,
                                    meta={"prompt": prompt, "n_path_cols": len(cols)}))
    return out
