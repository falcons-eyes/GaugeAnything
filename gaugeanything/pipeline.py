"""GaugeAnything v0 — composition pipeline (Stage 0).

image + prompt → segmenter → instance mask → scale resolver → geometric metrology
→ set of Inspection Atoms {mask, label, count, metrics(mm±σ), confidence}

Implements the Promptable Quantitative Inspection task formalization of VISION_DESIGN §4.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .geometry import GeometryMetrics, measure, pairwise_spacing
from .scale import ScaleResult, resolve
from .segmenters import Instance, get_segmenter


@dataclass
class InspectionAtom:
    """Atomic inspection unit — the output unit of Parallel Inspection Decoding (VISION_DESIGN §4)."""

    label: str
    confidence: float
    metrics: GeometryMetrics
    instance_id: int = 0

    def to_dict(self) -> dict:
        return {"id": self.instance_id, "label": self.label,
                "confidence": round(self.confidence, 3), **self.metrics.scaled()}


@dataclass
class InspectionResult:
    atoms: list[InspectionAtom] = field(default_factory=list)
    count: int = 0
    scale: ScaleResult | None = None
    spacing_mm: np.ndarray | None = None  # inter-instance distance matrix

    def summary(self) -> str:
        lines = [f"instances: {self.count}"]
        if self.scale:
            lines.append(f"scale: {self.scale.mm_per_px:.4f} mm/px "
                         f"({self.scale.method}, refs={self.scale.n_refs}, σ={self.scale.std:.4f})")
        else:
            lines.append("scale: unresolved → px units")
        for a in self.atoms:
            m = a.metrics
            if m.kind == "thin":
                lines.append(f"  [{a.instance_id}] {a.label}: width mean {m.width_mean:.2f}{m.unit} "
                             f"/ max {m.width_max:.2f} / p95 {m.width_p95:.2f}, "
                             f"length {m.length:.1f}{m.unit} (conf {a.confidence:.2f})")
            else:
                lines.append(f"  [{a.instance_id}] {a.label}: equiv diameter {m.equiv_diameter:.2f}{m.unit}, "
                             f"{m.length:.1f}×{m.width_mean:.1f}{m.unit} (conf {a.confidence:.2f})")
        if self.spacing_mm is not None and self.spacing_mm.size:
            iu = np.triu_indices_from(self.spacing_mm, k=1)
            vals = self.spacing_mm[iu]
            lines.append(f"  spacing: mean {vals.mean():.1f} / min {vals.min():.1f}")
        return "\n".join(lines)

    def to_json(self) -> str:
        return json.dumps({
            "count": self.count,
            "scale": ({"mm_per_px": self.scale.mm_per_px, "method": self.scale.method}
                      if self.scale else None),
            "atoms": [a.to_dict() for a in self.atoms],
        }, ensure_ascii=False, indent=2)


def inspect(
    image: np.ndarray,
    prompt: str,
    *,
    segmenter: str = "sam3",
    kind: str = "auto",
    # scale inputs (priority fallback: aruco → known_object → manual)
    marker_size_mm: float | None = None,
    ref_bbox: tuple | None = None,
    ref_size_mm: float | None = None,
    manual_mm_per_px: float | None = None,
    max_instances: int = 100,
) -> InspectionResult:
    """GaugeAnything v0 entry point."""
    seg = get_segmenter(segmenter)
    instances: list[Instance] = seg(image, prompt)[:max_instances]

    scale = resolve(image, marker_size_mm=marker_size_mm, ref_bbox=ref_bbox,
                    ref_size_mm=ref_size_mm, manual_mm_per_px=manual_mm_per_px)
    mm_per_px = scale.mm_per_px if scale else None

    atoms = []
    for i, inst in enumerate(instances):
        g = measure(inst.mask, mm_per_px=mm_per_px, kind=kind)
        atoms.append(InspectionAtom(label=inst.label, confidence=inst.score,
                                    metrics=g, instance_id=i))
    spacing = pairwise_spacing([a.metrics for a in atoms], mm_per_px) if len(atoms) > 1 else None
    return InspectionResult(atoms=atoms, count=len(atoms), scale=scale, spacing_mm=spacing)
