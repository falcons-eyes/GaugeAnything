"""Mask geometry module — the metrology core of GaugeAnything.

Binary mask → metric dimensions. Two geometry classes:
  - thin (crack/weld-seam/wire): skeleton + EDT → width profile, length
  - blob (bolt-head/part/defect): equivalent diameter, minimum bounding rectangle W×H, area

Width estimation principle: the Euclidean distance transform (EDT) is the distance from each
foreground pixel to the background. On the skeleton (medial axis), EDT×2 = local width.
Validated to within ±10% on synthetic GT (selftest.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

try:
    from skimage.morphology import skeletonize
    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False


@dataclass
class GeometryMetrics:
    """Geometry measurement result for a single instance. Unit is px when mm_per_px is unspecified."""

    kind: str                      # "thin" | "blob"
    unit: str                      # "mm" | "px"
    area: float = 0.0
    length: float = 0.0            # thin: skeleton length / blob: major axis
    width_mean: float = 0.0        # thin: width-profile mean / blob: minor axis
    width_max: float = 0.0
    width_p95: float = 0.0
    equiv_diameter: float = 0.0    # blob: equivalent diameter
    width_profile: np.ndarray = field(default_factory=lambda: np.empty(0), repr=False)
    centroid: tuple[float, float] = (0.0, 0.0)  # (row, col) px — for spacing computation

    def scaled(self) -> dict:
        """Summary dict (for JSON serialization)."""
        return {
            "kind": self.kind, "unit": self.unit,
            "area": round(self.area, 3), "length": round(self.length, 3),
            "width_mean": round(self.width_mean, 3), "width_max": round(self.width_max, 3),
            "width_p95": round(self.width_p95, 3),
            "equiv_diameter": round(self.equiv_diameter, 3),
        }


def _aspect_ratio(mask: np.ndarray) -> float:
    """Skeleton-length to mean-width ratio, used for automatic thin/blob classification."""
    area = float(mask.sum())
    if area == 0:
        return 0.0
    skel = skeletonize(mask)
    skel_len = float(skel.sum())
    if skel_len < 3:
        return 0.0
    mean_w = area / skel_len
    return skel_len / max(mean_w, 1e-6)


def classify_kind(mask: np.ndarray, thin_threshold: float = 8.0) -> str:
    """Automatic mask-shape classification. A large length/width ratio means thin (crack-like)."""
    if not _HAS_SKIMAGE:
        return "blob"
    return "thin" if _aspect_ratio(mask.astype(bool)) >= thin_threshold else "blob"


def measure_thin(mask: np.ndarray, mm_per_px: float | None = None) -> GeometryMetrics:
    """Crack-like: skeleton medial-axis width profile + length.

    - width profile = 2 × EDT[skeleton pixels]
    - length = skeleton pixel count × 1.05 (approximate diagonal-connectivity correction)
    """
    if not _HAS_SKIMAGE:
        raise RuntimeError("scikit-image required: pip install scikit-image")
    m = mask.astype(bool)
    s = mm_per_px if mm_per_px else 1.0
    unit = "mm" if mm_per_px else "px"

    edt = ndimage.distance_transform_edt(m)
    skel = skeletonize(m)
    widths_px = 2.0 * edt[skel]
    if widths_px.size == 0:
        return GeometryMetrics(kind="thin", unit=unit)

    cy, cx = ndimage.center_of_mass(m)
    return GeometryMetrics(
        kind="thin", unit=unit,
        area=float(m.sum()) * s * s,
        length=float(skel.sum()) * 1.05 * s,
        width_mean=float(widths_px.mean()) * s,
        width_max=float(widths_px.max()) * s,
        width_p95=float(np.percentile(widths_px, 95)) * s,
        width_profile=widths_px * s,
        centroid=(float(cy), float(cx)),
    )


def measure_blob(mask: np.ndarray, mm_per_px: float | None = None) -> GeometryMetrics:
    """Part-like: equivalent diameter + major/minor axes (moment-of-inertia based, no cv2 needed)."""
    m = mask.astype(bool)
    s = mm_per_px if mm_per_px else 1.0
    unit = "mm" if mm_per_px else "px"
    area_px = float(m.sum())
    if area_px == 0:
        return GeometryMetrics(kind="blob", unit=unit)

    ys, xs = np.nonzero(m)
    cy, cx = ys.mean(), xs.mean()
    # covariance eigenvalues → major/minor axis lengths (Gaussian-equivalent 4σ approximation)
    cov = np.cov(np.stack([ys - cy, xs - cx]))
    evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
    major = 4.0 * np.sqrt(max(evals[0], 0))
    minor = 4.0 * np.sqrt(max(evals[-1], 0))
    return GeometryMetrics(
        kind="blob", unit=unit,
        area=area_px * s * s,
        length=float(major) * s,
        width_mean=float(minor) * s,
        width_max=float(minor) * s,
        width_p95=float(minor) * s,
        equiv_diameter=float(2.0 * np.sqrt(area_px / np.pi)) * s,
        centroid=(float(cy), float(cx)),
    )


def measure(mask: np.ndarray, mm_per_px: float | None = None, kind: str = "auto") -> GeometryMetrics:
    """Mask → measurement. With kind="auto", classify thin/blob by shape."""
    if kind == "auto":
        kind = classify_kind(mask)
    return measure_thin(mask, mm_per_px) if kind == "thin" else measure_blob(mask, mm_per_px)


def pairwise_spacing(metrics: list[GeometryMetrics], mm_per_px: float | None = None) -> np.ndarray:
    """Matrix of inter-instance centroid distances (e.g. bolt spacing). centroid is in px, so scale it here."""
    s = mm_per_px if mm_per_px else 1.0
    c = np.array([m.centroid for m in metrics])
    if len(c) < 2:
        return np.empty((0, 0))
    return np.linalg.norm(c[:, None] - c[None], axis=2) * s
