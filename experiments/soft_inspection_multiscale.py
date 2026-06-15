"""Soft Inspection v2 — 확산형 결함 다중스케일 국소잔차 검출.

한계(ANALYSIS 2026-06-15): magnetic-tile 확산형 결함(uneven/fray)에서 order-2 전역
다항 조명모델 잔차(mura_severity)의 픽셀 ROC-AUC가 0.62/0.69 — 거의 우연(0.5).
원인: 전역 저차 다항은 복잡한 배경 조도장을 못 따라가 결함과 배경을 분리 못 함.

개선 아이디어 — 결함은 특정 공간주파수 대역에 산다. 전역 모델 대신:
  (1) multiscale_residual: 여러 σ의 Gaussian 배경을 빼 band-pass 잔차를 합성.
      배경(저주파)을 국소적으로 추정 → 전역 다항보다 조도장을 잘 제거.
  (2) local_contrast_norm: (img - 국소평균)/(국소표준편차+eps) — 텍스처 정규화로
      배경 텍스처를 억제하고 이상 편차만 부각 (Mahalanobis 근사).
  (3) ms_lcn: 위 둘을 결합 (다중스케일 잔차를 국소대비로 정규화).

동일 프로토콜(픽셀 ROC-AUC, 임계 없음, --per 25)로 baseline(mura order-2)·raw-gray와
직접 비교. 학습 불필요·CPU.

실행: python experiments/soft_inspection_multiscale.py --per 25
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.gauge_multidomain import load_pair, mt_pairs  # noqa: E402
from gaugeanything.soft import mura_severity  # noqa: E402


def _gray(img: np.ndarray) -> np.ndarray:
    g = img.mean(2) if img.ndim == 3 else img
    return g.astype(np.float32)


def multiscale_residual(img: np.ndarray, sigmas=(4, 8, 16, 32)) -> np.ndarray:
    """band-pass: |g - GaussianBlur(g, σ)| 를 여러 σ에서 정규화 합성."""
    from scipy.ndimage import gaussian_filter
    g = _gray(img)
    acc = np.zeros_like(g)
    for s in sigmas:
        bg = gaussian_filter(g, s)
        r = np.abs(g - bg)
        rng = r.max() - r.min()
        if rng > 1e-6:
            acc += (r - r.min()) / rng
    return acc / len(sigmas)


def local_contrast_norm(img: np.ndarray, sigma: float = 12.0) -> np.ndarray:
    """(g - 국소평균)/(국소표준편차+eps) 의 절대값 — 텍스처 억제·이상 편차 부각."""
    from scipy.ndimage import gaussian_filter
    g = _gray(img)
    mu = gaussian_filter(g, sigma)
    var = gaussian_filter(g * g, sigma) - mu * mu
    std = np.sqrt(np.clip(var, 1e-6, None))
    return np.abs((g - mu) / (std + 1e-3))


def ms_lcn(img: np.ndarray, sigmas=(4, 8, 16, 32), norm_sigma: float = 24.0) -> np.ndarray:
    """다중스케일 잔차를 국소대비(저주파 std)로 정규화."""
    from scipy.ndimage import gaussian_filter
    g = _gray(img)
    std = np.sqrt(np.clip(gaussian_filter(g * g, norm_sigma) - gaussian_filter(g, norm_sigma) ** 2, 1e-6, None))
    acc = np.zeros_like(g)
    for s in sigmas:
        r = np.abs(g - gaussian_filter(g, s)) / (std + 1e-3)
        rng = r.max() - r.min()
        if rng > 1e-6:
            acc += (r - r.min()) / rng
    return acc / len(sigmas)


def _poly_basis(h: int, w: int, order: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy = (yy / h - 0.5) * 2; xx = (xx / w - 0.5) * 2
    cols = [np.ones_like(xx)]
    for o in range(1, order + 1):
        for i in range(o + 1):
            cols.append((xx ** (o - i)) * (yy ** i))
    return np.stack([c.ravel() for c in cols], 1)  # [HW, K]


def robust_residual(img: np.ndarray, order: int = 2, iters: int = 5) -> np.ndarray:
    """IRLS(Huber) robust 다항 배경 피팅. 결함을 outlier로 다운웨이트해 정상 조도장만
    적합 → 잔차가 결함을 더 강하게 부각. OLS 다항(mura)이 결함 쪽으로 끌려가는 문제 해소."""
    g = _gray(img)
    h, w = g.shape
    B = _poly_basis(h, w, order)          # [HW,K]
    y = g.ravel()
    wts = np.ones_like(y)
    coef = None
    for _ in range(iters):
        Bw = B * wts[:, None]
        coef, *_ = np.linalg.lstsq(Bw, y * wts, rcond=None)
        r = y - B @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6   # robust scale (MAD)
        k = 1.345 * s                                             # Huber 임계
        a = np.abs(r)
        wts = np.where(a <= k, 1.0, k / (a + 1e-9))
    bg = (B @ coef).reshape(h, w)
    return np.abs(g - bg)


def ridge_highpass(img: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """fray(가는 선형 결) 용 ridge/high-pass: Hessian 최대 고유값 절대치 근사."""
    from scipy.ndimage import gaussian_filter
    g = _gray(img)
    gxx = gaussian_filter(g, sigma, order=(0, 2))
    gyy = gaussian_filter(g, sigma, order=(2, 0))
    gxy = gaussian_filter(g, sigma, order=(1, 1))
    tmp = np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2)
    return np.maximum(np.abs((gxx + gyy + tmp) / 2), np.abs((gxx + gyy - tmp) / 2))


def auc(score: np.ndarray, gt: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score
    y = gt.ravel().astype(int)
    if y.sum() == 0 or y.sum() == y.size:
        return None
    try:
        return float(roc_auc_score(y, score.ravel().astype(np.float32)))
    except ValueError:
        return None


DETECTORS = {
    "baseline_mura_order2": lambda img: mura_severity(img, order=2)["soft_map"],
    "multiscale_residual": multiscale_residual,
    "robust_poly_order1": lambda img: robust_residual(img, order=1),
    "robust_poly_order2": lambda img: robust_residual(img, order=2),
    "robust_poly_order3": lambda img: robust_residual(img, order=3),
    "ridge_highpass": ridge_highpass,
    "robust2_plus_ridge": lambda img: (lambda r, e: r / (r.max() + 1e-6) + e / (e.max() + 1e-6))(
        robust_residual(img, order=2), ridge_highpass(img)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("experiments/results/soft_inspection_multiscale.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    print("=== Soft Inspection v2 — 다중스케일 국소잔차 ===")
    out = {}
    for defect in ("Uneven", "Fray"):
        pairs = mt_pairs(defect)
        if not pairs:
            print(f"  ! MT_{defect} 없음"); continue
        idx = rng.permutation(len(pairs))[: args.per]
        accs = {k: [] for k in DETECTORS}
        for k in idx:
            ip, mp, _ = pairs[k]
            img, gt = load_pair(ip, mp)
            if gt.sum() < 30:
                continue
            for name, fn in DETECTORS.items():
                try:
                    a = auc(fn(img), gt)
                except Exception:
                    a = None
                if a is not None:
                    accs[name].append(a)
        out[defect] = {name: (round(float(np.mean(v)), 4) if v else None) for name, v in accs.items()}
        out[defect]["n"] = int(max(len(v) for v in accs.values()))
        print(f"\n[MT_{defect}]  n={out[defect]['n']}")
        for name in DETECTORS:
            base = out[defect]["baseline_mura_order2"]
            v = out[defect][name]
            delta = f"  (Δ{(v-base)*100:+.1f}pt)" if (v is not None and base is not None and name != "baseline_mura_order2") else ""
            print(f"  {name:24s} AUC {v}{delta}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\n결과 저장: {args.out}")
    print("주: AUC>0.5 = 연속맵이 결함을 정상보다 높게 랭크. baseline 대비 Δ가 개선폭.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
