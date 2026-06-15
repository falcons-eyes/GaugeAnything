"""krkCMd cross-source — signal-based 균열폭이 mask-based보다 조건이동에 강건한가.

한계(ANALYSIS 2026-06-15): 얇은 균열폭을 mask로 풀면 40~62% 오차; signal-based는
krkCMd에서만 검증됨. 진짜 cross-source 일반화는 미검증.

krkCMd는 4 series(폭 0.23/0.28mm × 2/20개월) = 실제 도메인 변화. 각 row는 501점
강도 프로파일(신호)과 MANwidth(독립 물리 GT, μm)를 가짐. 한 series로 학습/보정 →
나머지 held-out series로 테스트 = 미관측 조건 일반화.

같은 프로파일에 세 추정기(모두 source에서만 보정, 공정 비교):
  - mask_global_thresh : 전역 절대 임계 이진화 후 연속 픽셀폭 (대비 민감 → 조건이동에 취약).
  - signal_fwhm        : 프로파일별 상대 half-depth 폭 (대비 불변, 학습無).
  - signal_cnn1d       : source 프로파일로 학습한 1D CNN.
각 raw에 source-only 선형보정(a·raw+b→μm) 적용 후 held-out series에서 MAE(μm) 비교.

실행: python experiments/krkcmd_cross_source.py --source CMd_0.23_2mths --epochs 60
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.krkcmd_profile_eval import read_rows  # noqa: E402

PX_TO_UM = 3.96875


def valley(prof: np.ndarray) -> np.ndarray:
    """크랙=어두운 골. 위로 볼록한 'depth' 신호로 변환 (배경=0, 골 최대)."""
    base = np.median(np.concatenate([prof[:50], prof[-50:]]))   # 양끝 배경 추정
    d = base - prof
    return np.clip(d, 0, None)


def signal_fwhm(prof: np.ndarray) -> float:
    """프로파일별 상대 half-depth 폭(px, 서브픽셀 선형보간). 대비 불변."""
    d = valley(prof)
    pk = d.max()
    if pk <= 1e-6:
        return 0.0
    half = pk * 0.5
    c = int(np.argmax(d))
    # 좌/우로 half 교차점 서브픽셀
    li = c
    while li > 0 and d[li] > half:
        li -= 1
    ri = c
    while ri < len(d) - 1 and d[ri] > half:
        ri += 1
    def interp(a, b):
        if d[b] == d[a]:
            return float(b)
        return a + (d[a] - half) / (d[a] - d[b])
    left = interp(li, li + 1)
    right = interp(ri, ri - 1)
    return abs(right - left)


def mask_global_thresh(prof: np.ndarray, T: float) -> float:
    """전역 절대 임계 T 이진화 → 최저점 주변 연속 below-T 픽셀폭. 대비/밝기 민감."""
    below = prof < T
    c = int(np.argmin(prof))
    if not below[c]:
        return 0.0
    l = c
    while l > 0 and below[l - 1]:
        l -= 1
    r = c
    while r < len(prof) - 1 and below[r + 1]:
        r += 1
    return float(r - l + 1)


def fit_lin(raw, gt):
    A = np.vstack([raw, np.ones_like(raw)]).T
    a, b = np.linalg.lstsq(A, gt, rcond=None)[0]
    return float(a), float(b)


def mae(pred, gt):
    return float(np.abs(pred - gt).mean())


def train_cnn1d(X, y, dev, epochs, seed=0):
    """타깃을 z-정규화해 학습(안정). 반환 net + (y_mean,y_std)로 역정규화."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    ym, ys = float(y.mean()), float(y.std() + 1e-6)
    yn = (y - ym) / ys
    net = nn.Sequential(
        nn.Conv1d(1, 16, 7, padding=3), nn.BatchNorm1d(16), nn.ReLU(True), nn.MaxPool1d(2),
        nn.Conv1d(16, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(True), nn.MaxPool1d(2),
        nn.Conv1d(32, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(True),
        nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(32, 1),
    ).to(dev)
    Xt = torch.from_numpy(X).float().unsqueeze(1).to(dev)
    yt = torch.from_numpy(yn).float().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bs = 256
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = torch.abs(net(Xt[idx]).squeeze(1) - yt[idx]).mean()
            loss.backward(); opt.step()
        sch.step()
    net.eval()
    return net, (ym, ys)


def cnn_pred(net, denorm, X, dev):
    import torch
    ym, ys = denorm
    with torch.no_grad():
        out = []
        Xt = torch.from_numpy(X).float().unsqueeze(1).to(dev)
        for i in range(0, len(Xt), 512):
            out.append(net(Xt[i:i + 512]).squeeze(1).cpu().numpy())
    return np.concatenate(out) * ys + ym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="CMd_0.23_2mths")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--out", type=Path, default=Path("experiments/results/krkcmd_cross_source.json"))
    args = ap.parse_args()
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    rows = read_rows()
    series = sorted({r["series"] for r in rows})
    print(f"=== krkCMd cross-source ===  source={args.source}  series={series}  dev={dev}", flush=True)

    P = np.stack([r["x"] for r in rows])
    Y = np.array([r["MANwidth"] for r in rows], np.float32)
    S = np.array([r["series"] for r in rows])
    DLM = np.array([r["DLMwidth"] for r in rows], np.float32)  # 저자 signal(미분법), 학습無
    AED = np.array([r["AEDwidth"] for r in rows], np.float32)  # 저자 signal(에지법), 학습無
    src = S == args.source
    print(f"source n={src.sum()}  held-out n={(~src).sum()}", flush=True)

    # 원시 특징
    fwhm = np.array([signal_fwhm(p) for p in P], np.float32)
    # 전역 임계 T: source 배경/골 통계로 결정 (정상적인 mask 파이프라인이 하는 일)
    T = float(np.median([np.median(np.concatenate([p[:50], p[-50:]])) for p in P[src]]) -
              0.5 * np.median([(np.median(np.concatenate([p[:50], p[-50:]])) - p.min()) for p in P[src]]))
    maskpx = np.array([mask_global_thresh(p, T) for p in P], np.float32)

    # source-only 선형보정
    a_f, b_f = fit_lin(fwhm[src], Y[src])
    a_m, b_m = fit_lin(maskpx[src], Y[src])
    pred_fwhm = a_f * fwhm + b_f
    pred_mask = a_m * maskpx + b_m

    # signal CNN: per-profile valley 정규화(이동/대비 불변) 후 source로 학습
    Pn = np.stack([valley(p) / (valley(p).max() + 1e-6) for p in P]).astype(np.float32)
    net, denorm = train_cnn1d(Pn[src], Y[src], dev, args.epochs)
    pred_cnn = cnn_pred(net, denorm, Pn, dev)

    methods = {"mask_global_thresh": pred_mask, "signal_fwhm": pred_fwhm,
               "signal_cnn1d": pred_cnn,
               "signal_DLM_author": DLM, "signal_AED_author": AED}
    result = {"source": args.source, "global_thresh_T": round(T, 2), "px_to_um": PX_TO_UM,
              "n_source": int(src.sum()),
              "source_fit_MAE_um": {m: round(mae(p[src], Y[src]), 2) for m, p in methods.items()},
              "heldout_by_series": {}, "heldout_macro_MAE_um": {}}
    held_series = [s for s in series if s != args.source]
    macro = {m: [] for m in methods}
    for s in held_series:
        mask_s = S == s
        result["heldout_by_series"][s] = {"n": int(mask_s.sum()),
            "MANwidth_mean_um": round(float(Y[mask_s].mean()), 1)}
        for m, p in methods.items():
            e = round(mae(p[mask_s], Y[mask_s]), 2)
            result["heldout_by_series"][s][m] = e
            macro[m].append(e)
    for m in methods:
        result["heldout_macro_MAE_um"][m] = round(float(np.mean(macro[m])), 2)

    print(f"\nsource-fit MAE(um): {result['source_fit_MAE_um']}")
    print("held-out series MAE(um):")
    for s in held_series:
        d = result["heldout_by_series"][s]
        cells = " | ".join(f"{m.replace('signal_','').replace('_author',''):>9s} {d[m]:6.1f}" for m in methods)
        print(f"  {s:18s} n={d['n']:5d} GT~{d['MANwidth_mean_um']:5.0f}um | {cells}")
    print(f"\nHELD-OUT MACRO MAE(um): {result['heldout_macro_MAE_um']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"결과 저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
