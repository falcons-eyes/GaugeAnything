"""Segmenter adapters — SAM 3 (primary) / SAM 2 (fallback) / threshold (for testing).

Common interface (Grounded-SAM composite contract + concept prompts):
    segment(image, prompt) -> list[Instance(mask, score, label)]

SAM 3: concept prompts (noun phrases/examples) → all instances (HF gated — license agreement + login required)
SAM 2: point/box prompts (Apache, non-gated)
threshold: deterministic fallback without a model — for metrology core verification
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Instance:
    mask: np.ndarray      # [H,W] bool
    score: float
    label: str = ""
    bbox: tuple | None = None  # (x1,y1,x2,y2)


def _mask_bbox(m: np.ndarray) -> tuple:
    ys, xs = np.nonzero(m)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


# ---------------------------------------------------------------------------
# threshold — fallback without a model (segments dark structures: cracks, etc.). Deterministic, for self-test.
# ---------------------------------------------------------------------------
def segment_threshold(image: np.ndarray, prompt: str = "", percentile: float | None = None,
                      min_area: int = 50) -> list[Instance]:
    from scipy import ndimage
    gray = image if image.ndim == 2 else image.mean(axis=2)
    if percentile is not None:
        thr = np.percentile(gray, percentile)
    else:
        # Otsu: more robust than percentile when dark structures are a minority (prevents background merging)
        try:
            from skimage.filters import threshold_otsu
            thr = threshold_otsu(gray)
        except ImportError:
            thr = (float(gray.min()) + float(gray.max())) / 2
    # skimage Otsu convention: the dark class is 'at or below' the threshold (foreground = > thr)
    binary = gray <= thr
    labeled, n = ndimage.label(binary)
    out = []
    for i in range(1, n + 1):
        m = labeled == i
        if m.sum() < min_area:
            continue
        out.append(Instance(mask=m, score=1.0, label=prompt or "dark_structure",
                            bbox=_mask_bbox(m)))
    return sorted(out, key=lambda x: -x.mask.sum())


# ---------------------------------------------------------------------------
# SAM 3 — concept prompt → all instances (HF transformers, gated weights)
# ---------------------------------------------------------------------------
_SAM3 = {}


def segment_sam3(image: np.ndarray, prompt: str, threshold: float = 0.5,
                 mask_threshold: float = 0.5, model_id: str = "facebook/sam3") -> list[Instance]:
    """SAM 3 image PCS: noun phrase → all instance masks. Loads model on first call (cached).

    Verified API (sam3_probe.py): Sam3Processor(images, text) → Sam3Model →
    post_process_instance_segmentation(outputs, threshold, mask_threshold, target_sizes)
    → [{scores, boxes, masks}]. (Do not use Auto*, as it is a Video variant.)
    """
    try:
        import torch
        from transformers import Sam3Model, Sam3Processor  # transformers>=5.10
    except ImportError as e:
        raise RuntimeError(
            "SAM 3 unavailable: after pip install -U 'transformers>=5.10' torch, "
            "agree to the license at https://huggingface.co/facebook/sam3 + hf auth login"
        ) from e
    if "model" not in _SAM3:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _SAM3["proc"] = Sam3Processor.from_pretrained(model_id)
        _SAM3["model"] = Sam3Model.from_pretrained(model_id, dtype=torch.bfloat16).to(dev).eval()
        _SAM3["dev"] = dev
    proc, model = _SAM3["proc"], _SAM3["model"]
    from PIL import Image as PILImage
    pil = PILImage.fromarray(image.astype(np.uint8))
    inputs = proc(images=pil, text=prompt, return_tensors="pt").to(_SAM3["dev"])
    import torch
    with torch.no_grad():
        out = model(**inputs)
    res = proc.post_process_instance_segmentation(
        out, threshold=threshold, mask_threshold=mask_threshold,
        target_sizes=[pil.size[::-1]])[0]
    instances = []
    for m, s in zip(res["masks"], res["scores"]):
        mb = np.asarray(m.cpu()).squeeze().astype(bool)
        if mb.sum() == 0:
            continue
        instances.append(Instance(mask=mb, score=float(s), label=prompt, bbox=_mask_bbox(mb)))
    return instances


# ---------------------------------------------------------------------------
# Prompt ensemble — handles synonym collapse (prompt brittleness)
# (progress/2026-06-11: countermeasure for the "fracture"→0.0, "pit"→0.0 finding)
# ---------------------------------------------------------------------------
# User vocabulary → verified prompt set. Unregistered prompts expand to themselves + base.
PROMPT_SETS: dict[str, list[str]] = {
    "crack": ["crack", "cracks", "thin dark crack"],
    "fracture": ["crack", "cracks", "fracture"],          # synonym → rescued via verified prompts
    "hole": ["hole", "small dark spot", "blowhole"],
    "pit": ["hole", "small dark spot", "pit"],
    "scratch": ["scratch", "crack", "dark line"],
}


def _mask_iou(a, b) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def segment_sam3_ensemble(image: np.ndarray, prompt: str, threshold: float = 0.4,
                          prompts: list[str] | None = None,
                          dedup_iou: float = 0.5) -> list[Instance]:
    """Union of instances across multiple prompts + IoU dedup (keeps highest score).

    Even if a single prompt collapses lexically (0.0), other prompts in the set rescue it.
    Cost: |prompts|× inference — recommend keeping to around 3 verified prompts.
    """
    plist = prompts or PROMPT_SETS.get(prompt.lower(), [prompt])
    pool: list[Instance] = []
    for p in plist:
        pool += segment_sam3(image, p, threshold=threshold)
    pool.sort(key=lambda i: -i.score)
    kept: list[Instance] = []
    for inst in pool:
        if all(_mask_iou(inst.mask, k.mask) < dedup_iou for k in kept):
            kept.append(inst)
    return kept


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
SEGMENTERS = {
    "threshold": segment_threshold,
    "sam3": segment_sam3,
    "sam3_ensemble": segment_sam3_ensemble,
}


def get_segmenter(name: str):
    if name not in SEGMENTERS:
        raise KeyError(f"unknown segmenter {name!r}; available: {list(SEGMENTERS)}")
    return SEGMENTERS[name]
