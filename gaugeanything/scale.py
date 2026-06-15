"""Scale resolver — three paths for pixel->mm conversion.

Validated gap (VISION_DESIGN section 3.1): no foundation model can do pixel->mm.
Priority-ordered fallback:
  1. ArUco/ChArUco markers (cv2.aruco) — the reference for field-capture protocols
  2. Known-dimension object (bolt-head specs like M8=13mm, etc.) — user/detector supplies the bbox
  3. Manual mm_per_px

Planar assumption: valid when the marker and the measurement target lie on the same
plane (e.g. a wall crack). If there is a depth difference, correcting with DA-V2 relative
depth is a v1 task (TODO).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cv2
    _HAS_CV2 = hasattr(cv2, "aruco")
except ImportError:
    cv2 = None
    _HAS_CV2 = False

# Standard bolt-head across-flats width (mm) — known-dimension reference
BOLT_HEAD_AF_MM = {"M4": 7.0, "M5": 8.0, "M6": 10.0, "M8": 13.0,
                   "M10": 16.0, "M12": 18.0, "M16": 24.0, "M20": 30.0}


@dataclass
class ScaleResult:
    mm_per_px: float
    method: str          # "aruco" | "known_object" | "manual"
    n_refs: int = 1      # number of references used (e.g. marker count)
    std: float = 0.0     # spread across references (confidence indicator)


def from_manual(mm_per_px: float) -> ScaleResult:
    return ScaleResult(mm_per_px=mm_per_px, method="manual")


def from_known_object(bbox_px: tuple[float, float, float, float], real_size_mm: float,
                      axis: str = "long") -> ScaleResult:
    """Known-dimension object bbox (x1,y1,x2,y2) and real size -> mm/px.
    axis: 'long'=long side (default), 'short'=short side, 'width'/'height'=specify axis."""
    w = abs(bbox_px[2] - bbox_px[0])
    h = abs(bbox_px[3] - bbox_px[1])
    px = {"long": max(w, h), "short": min(w, h), "width": w, "height": h}[axis]
    if px <= 0:
        raise ValueError("bbox size is 0")
    return ScaleResult(mm_per_px=real_size_mm / px, method="known_object")


def from_bolt_head(bbox_px: tuple[float, float, float, float], size: str = "M8") -> ScaleResult:
    """Use bolt-head specs as a free scale reference (the most common known dimension in the field)."""
    r = from_known_object(bbox_px, BOLT_HEAD_AF_MM[size], axis="short")
    r.method = f"known_object:bolt_{size}"
    return r


def from_aruco(image: np.ndarray, marker_size_mm: float,
               dictionary: int | None = None) -> ScaleResult | None:
    """Detect ArUco markers in the image -> mm/px from the mean side length in pixels.
    If multiple markers are visible, report the mean + spread. Returns None on detection failure."""
    if not _HAS_CV2:
        raise RuntimeError("opencv-contrib-python required (cv2.aruco)")
    if dictionary is None:
        dictionary = cv2.aruco.DICT_4X4_50
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None
    side_px = []
    for c in corners:  # c: [1,4,2] corner coordinates
        pts = c[0]
        sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
        side_px.append(float(np.mean(sides)))
    ratios = [marker_size_mm / s for s in side_px]
    return ScaleResult(mm_per_px=float(np.mean(ratios)), method="aruco",
                       n_refs=len(side_px), std=float(np.std(ratios)))


def make_aruco_board(marker_size_px: int = 200, margin: int = 40,
                     dictionary: int | None = None, marker_id: int = 0) -> np.ndarray:
    """Generate an ArUco marker image for validation/printing (used as GT in selftest)."""
    if not _HAS_CV2:
        raise RuntimeError("opencv-contrib-python required")
    if dictionary is None:
        dictionary = cv2.aruco.DICT_4X4_50
    d = cv2.aruco.getPredefinedDictionary(dictionary)
    img = cv2.aruco.generateImageMarker(d, marker_id, marker_size_px)
    return cv2.copyMakeBorder(img, margin, margin, margin, margin,
                              cv2.BORDER_CONSTANT, value=255)


@dataclass
class PlaneScale:
    """Homography-based planar scale — accurate mm measurement even under tilt (perspective).

    Unlike a scalar mm/px (frontal assumption), it estimates a homography H from the marker's
    4 corners to the mm plane, mapping pixel coordinates to mm coordinates on the marker plane.
    Valid for measurements on the same plane as the marker.
    """

    H: np.ndarray            # 3x3, px -> mm (marker plane coordinates)
    method: str = "aruco_homography"
    n_refs: int = 1

    def to_plane_mm(self, pts_px: np.ndarray) -> np.ndarray:
        """[N,2] pixels -> [N,2] mm plane coordinates."""
        p = np.concatenate([pts_px.astype(np.float64), np.ones((len(pts_px), 1))], 1)
        q = (self.H @ p.T).T
        return q[:, :2] / q[:, 2:3]

    def distance_mm(self, p1, p2) -> float:
        a, b = self.to_plane_mm(np.array([p1, p2], np.float64))
        return float(np.linalg.norm(a - b))

    def local_mm_per_px(self, at_px) -> float:
        """Local scale near the given pixel (mean mm size of a 1px displacement)."""
        x, y = at_px
        pts = np.array([[x, y], [x + 1, y], [x, y + 1]], np.float64)
        m = self.to_plane_mm(pts)
        return float((np.linalg.norm(m[1] - m[0]) + np.linalg.norm(m[2] - m[0])) / 2)


def plane_from_aruco(image: np.ndarray, marker_size_mm: float,
                     dictionary: int | None = None) -> PlaneScale | None:
    """ArUco marker's 4 corner points -> px->mm homography. Tilt-corrected scale (superset of from_aruco)."""
    if not _HAS_CV2:
        raise RuntimeError("opencv-contrib-python required")
    if dictionary is None:
        dictionary = cv2.aruco.DICT_4X4_50
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary),
                                  cv2.aruco.DetectorParameters())
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or len(ids) == 0:
        return None
    src = corners[0][0].astype(np.float64)                      # detected corners (px)
    s = marker_size_mm
    dst = np.array([[0, 0], [s, 0], [s, s], [0, s]], np.float64)  # mm plane
    H, _ = cv2.findHomography(src, dst)
    if H is None:
        return None
    return PlaneScale(H=H, n_refs=len(corners))


def resolve(image: np.ndarray | None = None, *, marker_size_mm: float | None = None,
            ref_bbox: tuple | None = None, ref_size_mm: float | None = None,
            manual_mm_per_px: float | None = None) -> ScaleResult | None:
    """Priority fallback: aruco -> known_object -> manual. Returns None if all fail (output in px units)."""
    if image is not None and marker_size_mm and _HAS_CV2:
        r = from_aruco(image, marker_size_mm)
        if r is not None:
            return r
    if ref_bbox is not None and ref_size_mm:
        return from_known_object(ref_bbox, ref_size_mm)
    if manual_mm_per_px:
        return from_manual(manual_mm_per_px)
    return None
