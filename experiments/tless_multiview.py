"""N2-MV — T-LESS multi-view consensus: 단일뷰 plane-scale 붕괴를 다중시점 합의로 복원.

한계(ANALYSIS 2026-06-15): tless_upper_bound 단일뷰 plane-scale는 오목·대칭·길쭉
부품(obj 13/14/24)에서 14~35% 오차. 원인 — 기울어진 부품의 max-chord 양 끝점이
중심깊이 t_z와 다른 깊이에 있고, foreshortening이 투영 chord를 **항상 짧게** 만든다.

핵심 통찰: foreshortening은 단조 축소이므로, 같은 물리 인스턴스를 여러 시점에서
측정해 **고분위(q90) 합의**를 취하면 가장 정면에 가까운(최대 신뢰) 시점이 선택돼
부품의 진짜 캘리퍼 최대치수를 복원한다. T-LESS test 씬은 고정 물체배열을 수백
시점에서 촬영하므로(=같은 (scene,instance)가 다수 뷰) 이 합의가 자연스럽다.

과제 정의 (단일뷰 baseline과 공정 비교):
  GT_obj = 모델 정점 캘리퍼 최대치수 (부품당 고정 물리 스펙, BOP mm).
  per-view est_i = px_mask_maxchord_i * t_z_i / fx_i  (기존 plane-scale, 동일).
  single-view = per-view est의 인스턴스별 중앙값 (한 시점이 주는 값).
  multi-view  = consensus(est over views)  — q90 / trimmed-max 등.
  rel = |est - GT_obj| / GT_obj.

실행: python experiments/tless_multiview.py --scenes 6 --imgs 120 --visib 0.9
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.tless_upper_bound import load_ply_vertices, max_chord_2d  # noqa: E402

TLESS = Path("datasets/tless")


def caliper_max(V: np.ndarray) -> float:
    """모델 정점의 3D 캘리퍼 최대치수 (convex hull 정점쌍 전수)."""
    from scipy.spatial import ConvexHull
    try:
        hv = ConvexHull(V).vertices
    except Exception:
        hv = np.arange(len(V))
    P = V[hv]
    d2 = ((P[:, None] - P[None]) ** 2).sum(-1)
    return float(np.sqrt(d2.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=6)
    ap.add_argument("--imgs", type=int, default=120, help="씬당 시점 수 (많을수록 합의 강함)")
    ap.add_argument("--visib", type=float, default=0.9)
    ap.add_argument("--min-views", type=int, default=5)
    ap.add_argument("--out", type=Path, default=Path("experiments/results/tless_multiview.json"))
    args = ap.parse_args()

    from PIL import Image
    models_dir = TLESS / "models_eval"
    if not models_dir.exists():
        models_dir = TLESS / "models_cad"
    scene_dirs = sorted((TLESS / "test_primesense").iterdir())[: args.scenes]
    print(f"=== N2-MV T-LESS multi-view consensus ===  scenes={len(scene_dirs)} imgs/scene<={args.imgs}", flush=True)

    model_cache: dict[int, np.ndarray] = {}
    caliper_cache: dict[int, float] = {}
    # 물리 인스턴스 = (scene, gi). 그 안에 여러 시점의 per-view est 축적.
    inst: dict[tuple, dict] = {}

    for sd in scene_dirs:
        cam = json.loads((sd / "scene_camera.json").read_text())
        gt = json.loads((sd / "scene_gt.json").read_text())
        gti = json.loads((sd / "scene_gt_info.json").read_text())
        im_ids = sorted(gt.keys(), key=int)[: args.imgs]
        for im in im_ids:
            K = np.array(cam[im]["cam_K"]).reshape(3, 3)
            fx = K[0, 0]
            for gi, (obj, info) in enumerate(zip(gt[im], gti[im])):
                if info.get("visib_fract", 0) < args.visib:
                    continue
                oid = obj["obj_id"]
                if oid not in model_cache:
                    V = load_ply_vertices(models_dir / f"obj_{oid:06d}.ply")
                    model_cache[oid] = V
                    caliper_cache[oid] = caliper_max(V)
                t = np.array(obj["cam_t_m2c"]).reshape(3)
                mp = sd / "mask_visib" / f"{int(im):06d}_{gi:06d}.png"
                if not mp.exists():
                    continue
                m = np.array(Image.open(mp)) > 0
                ys, xs = np.nonzero(m)
                if len(xs) < 30:
                    continue
                px_mask, _, _ = max_chord_2d(np.stack([xs, ys], 1).astype(np.float64))
                est = px_mask * float(t[2]) / fx
                key = (sd.name, gi)
                d = inst.setdefault(key, {"obj": oid, "est": []})
                d["est"].append(est)

    # 인스턴스별 단일뷰 vs 다중뷰 합의 평가
    aggs = {
        "single_view_median": lambda e: float(np.median(e)),
        "q75": lambda e: float(np.quantile(e, 0.75)),
        "q90": lambda e: float(np.quantile(e, 0.90)),
        "trimmed_top20_mean": lambda e: float(np.mean(np.sort(e)[-max(1, len(e) // 5):])),
    }
    per_obj_rel: dict[str, dict[int, list]] = {a: {} for a in aggs}
    rel_all: dict[str, list] = {a: [] for a in aggs}
    n_inst = 0
    for key, d in inst.items():
        e = np.array(d["est"])
        if len(e) < args.min_views:
            continue
        n_inst += 1
        gt_obj = caliper_cache[d["obj"]]
        for a, fn in aggs.items():
            rel = abs(fn(e) - gt_obj) / max(gt_obj, 1e-6)
            rel_all[a].append(rel)
            per_obj_rel[a].setdefault(d["obj"], []).append(rel)

    def summ(rels):
        r = np.array(rels)
        return {"n": len(r), "rel_err_mean": round(float(r.mean()), 4),
                "rel_err_median": round(float(np.median(r)), 4),
                "pass@5pct": round(float((r <= 0.05).mean()), 3),
                "pass@10pct": round(float((r <= 0.10).mean()), 3),
                "worst": round(float(r.max()), 4)}

    focus = [13, 14, 24]  # 한계에서 지목된 오목/대칭/길쭉 부품
    summary = {"n_instances": n_inst, "views_per_inst_median": int(np.median([len(d["est"]) for d in inst.values()])),
               "task": "object caliper max-dimension (fixed BOP spec) from plane-scale, per physical instance",
               "aggregators": {a: summ(rel_all[a]) for a in aggs},
               "focus_obj_per_median": {a: {str(o): round(float(np.median(per_obj_rel[a].get(o, [9]))), 4) for o in focus}
                                         for a in aggs}}
    print(f"\ninstances={n_inst}  median views/inst={summary['views_per_inst_median']}")
    for a in aggs:
        s = summary["aggregators"][a]
        print(f"  [{a:20s}] mean {s['rel_err_mean']*100:5.2f}%  median {s['rel_err_median']*100:5.2f}%  "
              f"worst {s['worst']*100:5.1f}%  ±10% {s['pass@10pct']*100:.0f}%")
    print("  focus obj(13/14/24) median rel:")
    for a in aggs:
        print(f"    {a:20s} {summary['focus_obj_per_median'][a]}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n결과 저장: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
