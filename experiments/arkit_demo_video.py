"""ARKitScenes 데모 영상 — 실내 방을 걸어다니며 가구 3D 치수를 측정.

더 큰 scene: 방 전체를 움직이는 카메라가 소파·테이블·의자·TV 등 가구의 3D bounding box를
프레임마다 투영해 length×width×height(cm)를 보여준다. object-scale(Objectron)을 넘어
room-scale로 'anything'을 확장.

박스/치수/포즈는 ARKitScenes 3DOD annotation(GT)에서 오므로 SAM3·GPU 불필요. Mac/CPU 실행.

선행 셋업 (1회): 한 scan 다운로드 →
    cd /tmp/arkit && curl -sO https://raw.githubusercontent.com/apple/ARKitScenes/main/download_data.py
    python3 download_data.py 3dod --split Validation --video_id 41069021 --download_dir /tmp/arkit/data

실행:
    python3 experiments/arkit_demo_video.py --root /tmp/arkit/data/3dod/Validation/41069021 \
        --video-id 41069021 --max-frames 80 --fps 12
출력: docs/assets/demos/room_<video_id>.mp4
ARKitScenes: Apple, 공개(research). https://github.com/apple/ARKitScenes
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

GREEN, AMBER, CY, GREY, WHITE = (54, 224, 176), (40, 170, 240), (34, 195, 230), (181, 200, 214), (255, 255, 255)
# 8 corners: nested sign loop (sx,sy,sz). 12 cuboid edges.
EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
LABEL_COL = {}


def corners(c, ax, R):
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                pts.append(c + R @ np.array([sx * ax[0] / 2, sy * ax[1] / 2, sz * ax[2] / 2]))
    return np.array(pts)


def main() -> int:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--video-id", required=True)
    ap.add_argument("--max-frames", type=int, default=80)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--scale", type=int, default=3, help="저해상 업스케일 배율")
    ap.add_argument("--out-mp4", type=Path, default=None)
    args = ap.parse_args()

    root = Path(args.root)
    vid = args.video_id
    F = root / f"{vid}_frames"
    out_mp4 = args.out_mp4 or Path(f"docs/assets/demos/room_{vid}.mp4")
    print(f"=== ARKitScenes demo: {vid} ===", flush=True)

    # traj: ts -> (R_w2c, t_w2c)
    traj = {}
    for ln in (F / "lowres_wide.traj").read_text().splitlines():
        t = ln.split()
        if len(t) < 7:
            continue
        R = cv2.Rodrigues(np.array([float(t[1]), float(t[2]), float(t[3])]))[0]
        traj[round(float(t[0]), 3)] = (R, np.array([float(t[4]), float(t[5]), float(t[6])]))

    ann = json.loads((root / f"{vid}_3dod_annotation.json").read_text())
    boxes = []
    for b in ann["data"]:
        o = b["segments"]["obb"]
        boxes.append((b["label"], np.array(o["centroid"]) * 0.01,
                      np.array(o["axesLengths"]) * 0.01, np.array(o["normalizedAxes"]).reshape(3, 3)))
    # 라벨별 색 (구분)
    pal = [(54, 224, 176), (40, 170, 240), (34, 195, 230), (255, 182, 72), (181, 120, 220), (120, 220, 140)]
    for lbl in sorted({b[0] for b in boxes}):
        LABEL_COL[lbl] = pal[len(LABEL_COL) % len(pal)]

    frames = sorted(glob.glob(str(F / "lowres_wide" / "*.png")))
    step = max(1, len(frames) // args.max_frames)
    picked = frames[::step][: args.max_frames]
    print(f"boxes {len(boxes)} ({len(LABEL_COL)} types) · frames {len(frames)} -> {len(picked)}", flush=True)

    S = args.scale
    rendered, total_measured = [], set()
    for k, fp in enumerate(picked):
        name = Path(fp).name
        ts = round(float(name.replace(f"{vid}_", "").replace(".png", "")), 3)
        key = min(traj, key=lambda kk: abs(kk - ts))
        if abs(key - ts) > 0.1:
            continue
        Rwc, twc = traj[key]
        pin = (F / "lowres_wide_intrinsics" / name.replace(".png", ".pincam")).read_text().split()
        W, H, fx, fy, cx, cy = (float(x) for x in pin)
        img = cv2.imread(fp)
        img = cv2.resize(img, (int(W) * S, int(H) * S), interpolation=cv2.INTER_CUBIC)
        Wp, Hp = int(W) * S, int(H) * S
        # 후보 박스: 모든 코너 카메라 앞 + 중심이 프레임 안 + 가까움. 가까운 순 top-5만.
        NEAR = 0.2

        def proj(X):                                              # 카메라 3D -> 이미지 2D
            return (fx * X[0] / X[2] + cx) * S, (fy * X[1] / X[2] + cy) * S

        cands = []
        for lbl, c, ax, R in boxes:
            cw = corners(c, ax, R)
            Xc = (Rwc @ cw.T).T + twc                            # [8,3] 카메라 좌표
            front = Xc[:, 2] > NEAR
            if front.sum() < 2:                                   # 거의 다 뒤 → 스킵
                continue
            zc = float(Xc[front, 2].mean())
            if zc > 5.0:
                continue
            # 화면에 보이는 부분 면적 (앞 코너만으로 근사)
            uf = (fx * Xc[front, 0] / Xc[front, 2] + cx) * S
            vf = (fy * Xc[front, 1] / Xc[front, 2] + cy) * S
            if uf.max() < 0 or uf.min() > Wp or vf.max() < 0 or vf.min() > Hp:
                continue
            iu0, iu1 = max(0, uf.min()), min(Wp, uf.max())
            iv0, iv1 = max(0, vf.min()), min(Hp, vf.max())
            vis_area = max(0, iu1 - iu0) * max(0, iv1 - iv0)
            if vis_area < 0.03 * Wp * Hp:
                continue
            cands.append((vis_area, lbl, c, ax, Xc))
        cands.sort(key=lambda x: -x[0])
        shown = 0
        for vis_area, lbl, c, ax, Xc in cands[:3]:
            col = LABEL_COL[lbl]
            for a, bb in EDGES:                                   # near-plane 클리핑하며 edge 그림
                p0, p1 = Xc[a].copy(), Xc[bb].copy()
                if p0[2] <= NEAR and p1[2] <= NEAR:
                    continue
                if p0[2] <= NEAR:
                    t = (NEAR - p0[2]) / (p1[2] - p0[2]); p0 = p0 + t * (p1 - p0)
                elif p1[2] <= NEAR:
                    t = (NEAR - p1[2]) / (p0[2] - p1[2]); p1 = p1 + t * (p0 - p1)
                x0, y0 = proj(p0); x1, y1 = proj(p1)
                cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), col, 2, cv2.LINE_AA)
            front = Xc[:, 2] > NEAR
            u = (fx * Xc[front, 0] / Xc[front, 2] + cx) * S
            v = (fy * Xc[front, 1] / Xc[front, 2] + cy) * S
            dims = sorted(ax * 100, reverse=True)
            cxp, cyp = int(np.clip(u.mean(), 0, Wp)), int(np.clip(v.min(), 0, Hp))
            txt = f"{lbl} {dims[0]:.0f}x{dims[1]:.0f}x{dims[2]:.0f}cm"
            cv2.putText(img, txt, (max(2, cxp - 50), max(14, cyp - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, txt, (max(2, cxp - 50), max(14, cyp - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            shown += 1
            total_measured.add(lbl + str(round(c[0], 1)))
        Wp, Hp = int(W) * S, int(H) * S
        cv2.rectangle(img, (0, 0), (Wp, 54), (14, 22, 32), -1)
        cv2.putText(img, "Room-scale: furniture dimensions as you walk through", (12, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, GREEN, 2, cv2.LINE_AA)
        cv2.putText(img, f"ARKitScenes RGB-D (Apple, public)  |  3D boxes from annotation  |  {shown} items  |  frame {k+1}/{len(picked)}",
                    (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREY, 1, cv2.LINE_AA)
        rendered.append(img)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for j, im in enumerate(rendered):
            cv2.imwrite(f"{td}/f{j:04d}.png", im)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
                        "-i", f"{td}/f%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out_mp4)], check=True)
    print(f"measured {len(total_measured)} distinct furniture items across the walk", flush=True)
    print(f"wrote {out_mp4} ({out_mp4.stat().st_size//1024}KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
