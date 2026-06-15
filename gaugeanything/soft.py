"""Soft Inspection — continuous representation of boundary-less/ambiguous defects (SOFT_INSPECTION.md).

Three tools:
  (a') fray  → guided_matte(): feather a SAM3 mask along image edges → soft alpha (matting-lite, license-clean)
  (b)  uneven→ illumination_residual()/mura_severity(): residual of a smooth illumination field = severity field
  measurement → soft_area/soft_iso_length/soft_width/severity_score: based on alpha partial-volume
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False


def _gray(image: np.ndarray) -> np.ndarray:
    g = image if image.ndim == 2 else image.mean(2)
    return g.astype(np.float32)


# ---------------------------------------------------------------------------
# (b) uneven/mura — illumination-field model + residual
# ---------------------------------------------------------------------------
def fit_poly_surface(gray: np.ndarray, order: int = 2) -> np.ndarray:
    """Fit a 2D polynomial surface (smooth illumination/background model). Returns: fitted surface."""
    h, w = gray.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xn, yn = xs / w, ys / h
    # monomials up to degree `order` [1, x, y, x^2, xy, y^2, ...]
    terms = [np.ones_like(xn)]
    for d in range(1, order + 1):
        for i in range(d + 1):
            terms.append((xn ** (d - i)) * (yn ** i))
    A = np.stack([t.ravel() for t in terms], 1)
    coef, *_ = np.linalg.lstsq(A, gray.ravel(), rcond=None)
    return (A @ coef).reshape(h, w).astype(np.float32)


def illumination_residual(image: np.ndarray, order: int = 2, mode: str = "subtract") -> np.ndarray:
    """image − smooth illumination field = residual. With mode='divide', image/illum−1 (multiplicative illumination)."""
    g = _gray(image)
    fit = fit_poly_surface(g, order)
    if mode == "divide":
        return (g / (fit + 1e-3) - 1.0).astype(np.float32)
    return (g - fit).astype(np.float32)


def mura_severity(image: np.ndarray, order: int = 2, smooth: float = 9.0,
                  detrend_cols: bool = False) -> dict:
    """uneven/mura severity (ISO 25178 areal roughness, on illumination-corrected residual).

    mura is low-frequency → smooth the residual to suppress high-frequency surface texture.
    detrend_cols: remove directional (grinding) texture via column medians. ⚠️ Dataset-specific
      option — it can also erase real vertical-direction defects, so default False (RIGOR_AUDIT C1).
      Enable explicitly only on surfaces where vertical texture dominates, e.g. magnetic tiles.
    Returns: {Sa, Sq, Ssk, Sku, soft_map[0..1], grad_p95}."""
    g = _gray(image)
    if detrend_cols:
        g = g - np.median(g, axis=0, keepdims=True)  # per-column normalization (suppress vertical texture)
    r = (g - fit_poly_surface(g, order)).astype(np.float32)
    Sa = float(np.mean(np.abs(r)))
    Sq = float(np.sqrt(np.mean(r ** 2)))
    Ssk = float(np.mean(r ** 3) / (Sq ** 3 + 1e-9))
    Sku = float(np.mean(r ** 4) / (Sq ** 4 + 1e-9))
    # soft anomaly map: smooth |residual| (preserve low-frequency mura, suppress texture) → robust normalization
    a = np.abs(r)
    if smooth > 0:
        from scipy.ndimage import gaussian_filter
        a = gaussian_filter(a, smooth)
    hi = np.percentile(a, 99) + 1e-6
    soft = np.clip(a / hi, 0, 1).astype(np.float32)
    gy, gx = np.gradient(r)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    return {"Sa": Sa, "Sq": Sq, "Ssk": Ssk, "Sku": Sku,
            "grad_p95": float(np.percentile(grad, 95)), "soft_map": soft}


# ---------------------------------------------------------------------------
# (a') fray — guided-filter matting (binary mask → soft alpha)
# ---------------------------------------------------------------------------
def guided_matte(image: np.ndarray, mask: np.ndarray, radius: int = 8,
                 eps: float = 1e-3, feather: int = 2) -> np.ndarray:
    """SAM3 binary mask → soft alpha. A guided filter feathers the boundary along image edges.
    license-clean (classical). PoC stand-in for learned matting."""
    g = _gray(image)
    gn = (g - g.min()) / (np.ptp(g) + 1e-6)
    m = mask.astype(np.float32)
    if feather and _HAS_CV2:
        m = cv2.GaussianBlur(m, (0, 0), feather)
    if _HAS_CV2 and hasattr(cv2, "ximgproc"):
        alpha = cv2.ximgproc.guidedFilter(gn.astype(np.float32), m, radius, eps)
    else:  # fallback: Gaussian feather only
        from scipy.ndimage import gaussian_filter
        alpha = gaussian_filter(m, radius / 2)
    return np.clip(alpha, 0, 1).astype(np.float32)


def trimap_from_mask(mask: np.ndarray, k: int = 15, it: int = 5) -> np.ndarray:
    """Matte-Anything auto-trimap: fg=1, unknown=0.5, bg=0 (erode/dilate)."""
    if not _HAS_CV2:
        raise RuntimeError("opencv required")
    m = (mask > 0).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    fg = cv2.erode(m, ker, iterations=it)
    bg = cv2.dilate(m, ker, iterations=it)
    tri = np.full(m.shape, 0.5, np.float32)
    tri[bg == 0] = 0.0
    tri[fg == 1] = 1.0
    return tri


# ---------------------------------------------------------------------------
# Soft measurement (partial-volume based)
# ---------------------------------------------------------------------------
def soft_area(alpha: np.ndarray, mm_per_px: float | None = None) -> float:
    """area = Σα (boundary partial-volume recovery). In mm² if mm_per_px is given."""
    s = (mm_per_px or 1.0) ** 2
    return float(alpha.sum() * s)


def soft_iso_length(alpha: np.ndarray, level: float = 0.5, mm_per_px: float | None = None) -> float:
    """Length of the α=level iso-contour (sub-pixel, marching squares)."""
    from skimage import measure
    s = mm_per_px or 1.0
    total = 0.0
    for c in measure.find_contours(alpha, level):
        total += float(np.sum(np.sqrt(np.sum(np.diff(c, axis=0) ** 2, 1))))
    return total * s


def soft_width(alpha: np.ndarray, level: float = 0.5, mm_per_px: float | None = None) -> dict:
    """soft width profile: approximated by integrating α perpendicular to the skeleton. For thin defects."""
    from scipy import ndimage
    from skimage.morphology import skeletonize
    s = mm_per_px or 1.0
    binm = alpha >= level
    if binm.sum() < 20:
        return {"mean": 0.0, "p95": 0.0}
    # soft width approximation: total α mass / skeleton length (mean of the perpendicular integral)
    skel = skeletonize(binm)
    skel_len = max(float(skel.sum()), 1.0)
    mean_w = float(alpha.sum() / skel_len)
    # p95 as an EDT-based auxiliary
    edt = ndimage.distance_transform_edt(binm)
    p95 = float(np.percentile(2 * edt[skel], 95)) if skel.sum() else 0.0
    return {"mean": mean_w * s, "p95": p95 * s}


def severity_score(alpha: np.ndarray, roi_area: int | None = None) -> dict:
    """Diffuse-defect severity = extent × intensity (ASTM D610-style log transfer) → grade."""
    roi = roi_area or alpha.size
    extent = float(alpha.sum() / max(roi, 1))            # 0..1 coverage
    inside = alpha[alpha > 0.05]
    intensity = float(np.percentile(inside, 90)) if inside.size else 0.0
    # log transfer (ASTM D610 uses an exponential scale) → 0..1 score
    score = float(np.clip(0.5 * np.log1p(extent * 100) / np.log1p(100) + 0.5 * intensity, 0, 1))
    grade = ("Good", "Fair", "Poor", "Severe")[min(int(score * 4), 3)]
    return {"extent": round(extent, 4), "intensity": round(intensity, 3),
            "score": round(score, 3), "grade": grade}


def area_uncertainty(alpha: np.ndarray, mm_per_px: float | None = None) -> float:
    """Closed-form approximation of area variance Var=Σα(1−α)·px⁴ (ignores spatial correlation, lower bound). Returns: std."""
    s = (mm_per_px or 1.0) ** 2
    var = float(np.sum(alpha * (1 - alpha)))
    return float(np.sqrt(var) * s)
