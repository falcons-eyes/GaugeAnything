"""PaDiM-lite — magnetic-tile 확산결함을 정상 패치특징 분포로 검출.

한계(ANALYSIS 2026-06-15): hand-crafted 연속맵(mura order-2, 다중스케일, robust 다항,
ridge — 8종 검증)이 uneven/fray에서 AUC 0.61/0.68을 못 넘김 → 방법 클래스의 천장.

전환: 확산결함은 MVTec-AD류 문제. 확립된 해법은 정상 분포 모델링(PaDiM/PatchCore).
  - MT_Free 952 정상 타일에서 사전학습 backbone(resnet18 layer1+2) 패치특징 추출.
  - 전역 가우시안 (μ, Σ) 적합 (비정렬 텍스처이므로 위치공유 전역 분포 + shrinkage).
  - 테스트 결함이미지: 패치별 Mahalanobis 거리 → 업샘플 → 픽셀 ROC-AUC vs GT.
PaDiM식 무작위 100채널 선택으로 차원·공분산 안정화. 학습 없는 추론(특징+거리)만.

실행: python experiments/mt_padim_lite.py --n-fit 250 --per 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.gauge_multidomain import load_pair, mt_pairs  # noqa: E402

DS = Path("datasets/magnetic_tile")
IMG = 256


def free_images() -> list[Path]:
    return sorted((DS / "MT_Free" / "Imgs").glob("*.jpg"))


def build_extractor(dev):
    import timm
    import torch
    m = timm.create_model("resnet18", pretrained=True, features_only=True, out_indices=(1, 2)).eval().to(dev)
    for p in m.parameters():
        p.requires_grad_(False)
    return m, torch


def feats_for(paths, model, torch, dev, sel=None, batch=16):
    """이미지 경로들 → 패치특징 [N_patches, D] (layer1+2 concat, layer1 해상도)."""
    import torch.nn.functional as F
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(paths), batch):
        ims = []
        for p in paths[i:i + batch]:
            img, _ = load_pair(p, p.with_suffix(".png")) if isinstance(p, Path) else (p, None)
            ims.append(img)
        x = np.stack([_resize_rgb(im) for im in ims]).transpose(0, 3, 1, 2)
        xt = (torch.from_numpy(x).float().to(dev) / 255.0 - mean) / std
        with torch.no_grad():
            f1, f2 = model(xt)
            f2u = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
            fc = torch.cat([f1, f2u], 1)              # [B, D, h, w]
        B, D, h, w = fc.shape
        fc = fc.permute(0, 2, 3, 1).reshape(-1, D)
        if sel is not None:
            fc = fc[:, sel]
        out.append(fc.cpu().numpy())
    return np.concatenate(out), (h, w)


def _resize_rgb(img):
    import cv2
    if img.ndim == 2:
        img = np.stack([img] * 3, -1)
    return cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)


def score_map(path, model, torch, dev, sel, mu, inv, hw):
    """단일 이미지 패치별 Mahalanobis 거리 맵 (원본 GT 크기로 업샘플)."""
    import cv2
    img, gt = load_pair(path, path.with_suffix(".png"))
    feat, (h, w) = feats_for([img], model, torch, dev, sel)   # [h*w, d]
    d = feat - mu
    maha = np.sqrt(np.einsum("nd,dk,nk->n", d, inv, d)).reshape(h, w)
    smap = cv2.resize(maha.astype(np.float32), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC)
    return smap, gt


def auc(score, gt):
    from sklearn.metrics import roc_auc_score
    y = gt.ravel().astype(int)
    if y.sum() == 0 or y.sum() == y.size:
        return None
    try:
        return float(roc_auc_score(y, score.ravel().astype(np.float32)))
    except ValueError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=250)
    ap.add_argument("--per", type=int, default=30)
    ap.add_argument("--dims", type=int, default=100, help="PaDiM식 무작위 채널 선택 수")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("experiments/results/mt_padim_lite.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, torch = build_extractor(dev)
    print(f"=== PaDiM-lite (resnet18 layer1+2, dev={dev}) ===", flush=True)

    # 전체 채널 차원 파악 후 무작위 sel
    fr = free_images()
    probe, _ = feats_for(fr[:1], model, torch, dev)
    D = probe.shape[1]
    sel = rng.permutation(D)[: min(args.dims, D)]
    print(f"feature dim {D} -> random {len(sel)} 선택", flush=True)

    fit_paths = list(rng.permutation(fr)[: args.n_fit])
    print(f"정상 적합 이미지 {len(fit_paths)}장 특징 추출...", flush=True)
    NF, _ = feats_for(fit_paths, model, torch, dev, sel)
    mu = NF.mean(0)
    cov = np.cov(NF, rowvar=False) + 0.01 * np.eye(len(sel))   # shrinkage
    inv = np.linalg.inv(cov)
    print(f"정상 패치 {NF.shape[0]}개로 전역 가우시안 적합 (D={len(sel)})", flush=True)

    out = {"protocol": {"backbone": "resnet18 layer1+2 (ImageNet)", "fit_normals": len(fit_paths),
                        "patches_fit": int(NF.shape[0]), "dims": len(sel), "img": IMG,
                        "scorer": "global Mahalanobis on patch features",
                        "baseline_handcrafted": {"Uneven": 0.6092, "Fray": 0.6808}}}
    for defect in ("Uneven", "Fray", "Blowhole", "Crack", "Break"):
        pairs = mt_pairs(defect)
        if not pairs:
            continue
        idx = rng.permutation(len(pairs))[: args.per]
        aucs = []
        for k in idx:
            ip, mp, _ = pairs[k]
            s, gt = score_map(ip, model, torch, dev, sel, mu, inv, None)
            if gt.sum() < 30:
                continue
            a = auc(s, gt)
            if a is not None:
                aucs.append(a)
        out[defect] = {"n": len(aucs), "padim_AUC": round(float(np.mean(aucs)), 4) if aucs else None}
        base = out["protocol"]["baseline_handcrafted"].get(defect)
        delta = f"  (baseline {base}, Δ{(out[defect]['padim_AUC']-base)*100:+.1f}pt)" if base else ""
        print(f"  [MT_{defect:8s}] n={out[defect]['n']:2d}  PaDiM AUC {out[defect]['padim_AUC']}{delta}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n결과 저장: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
