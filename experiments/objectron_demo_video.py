"""Objectron 데모 영상 — 일상 사물의 3D 치수를 핸드헬드 영상에서 측정.

다른 scene × 다른 object: 컵·의자·신발·병·노트북·자전거 등 시각적으로 완전히 다른 사물을
들고 찍은 영상에 3D bounding box(실치수 GT)를 투영해 length×width×height(m)를 표시한다.
"anything"의 범용성을 한눈에 보여준다 (Objectron, Google, 공개).

박스/치수는 데이터셋 annotation(3D box GT)에서 오므로 SAM3·GPU 불필요. Mac/CPU에서 실행.

선행 셋업 (1회): Objectron protobuf 스키마 컴파일 →
    mkdir -p /tmp/objectron/schema && cd /tmp/objectron/schema
    for p in annotation_data object a_r_capture_metadata; do
      curl -sO https://raw.githubusercontent.com/google-research-datasets/Objectron/master/objectron/schema/$p.proto; done
    pip install protobuf grpcio-tools
    python -m grpc_tools.protoc -I. --python_out=. *.proto

실행:
    python3 experiments/objectron_demo_video.py --seq cup/batch-16/47 --label cup --fps 12
출력: docs/assets/demos/object_<label>.mp4
Objectron: Google research dataset (공개, research use). https://github.com/google-research-datasets/Objectron
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

GREEN, AMBER, CY, GREY, WHITE = (54, 224, 176), (40, 170, 240), (34, 195, 230), (181, 200, 214), (255, 255, 255)
BASE = "https://storage.googleapis.com/objectron"
# 9-keypoint box: 0=center, 1..8=corners. 큐보이드 12 edges (1-indexed).
EDGES = [(1, 2), (1, 3), (1, 5), (2, 4), (2, 6), (3, 4), (3, 7), (4, 8), (5, 6), (5, 7), (6, 8), (7, 8)]
SCHEMA = Path("/tmp/objectron/schema")


def fetch(url, dst):
    if not dst.exists():
        urllib.request.urlretrieve(url, dst)
    return dst


def main() -> int:
    import cv2
    sys.path.insert(0, str(SCHEMA))
    import annotation_data_pb2 as ad

    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="예: cup/batch-16/47")
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--out-mp4", type=Path, default=None)
    args = ap.parse_args()

    out_mp4 = args.out_mp4 or Path(f"docs/assets/demos/object_{args.label.replace(' ', '_')}.mp4")
    tmp = Path(tempfile.gettempdir()) / "objectron_dl"
    tmp.mkdir(exist_ok=True)
    key = args.seq.replace("/", "_")
    print(f"=== Objectron demo: {args.seq} ({args.label}) ===", flush=True)
    ann = fetch(f"{BASE}/annotations/{args.seq}.pbdata", tmp / f"{key}.pbdata")
    mov = fetch(f"{BASE}/videos/{args.seq}/video.MOV", tmp / f"{key}.MOV")

    seq = ad.Sequence(); seq.ParseFromString(ann.read_bytes())
    dims = sorted([s for s in seq.objects[0].scale], reverse=True) if seq.objects else [0, 0, 0]
    fas = seq.frame_annotations
    print(f"object dims(m): {[round(d,3) for d in dims]}  frames: {len(fas)}", flush=True)

    cap = cv2.VideoCapture(str(mov))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n = min(len(frames), len(fas))
    step = max(1, n // args.max_frames)
    idxs = list(range(0, n, step))[: args.max_frames]
    H, W = frames[0].shape[:2]
    print(f"video {W}x{H}, {len(frames)} frames -> {len(idxs)} picked", flush=True)

    L, Wd, Ht = dims[0], dims[1], dims[2]
    rendered = []
    for k, i in enumerate(idxs):
        fr = frames[i].copy()                          # BGR
        fa = fas[i]
        for obj in fa.annotations:
            kp = obj.keypoints
            if len(kp) < 9:
                continue
            pts = [(int(p.point_2d.x * W), int(p.point_2d.y * H)) for p in kp]
            for a, b in EDGES:
                cv2.line(fr, pts[a], pts[b], GREEN, 2, cv2.LINE_AA)
            for p in pts[1:]:
                cv2.circle(fr, p, 3, CY, -1, cv2.LINE_AA)
            cv2.circle(fr, pts[0], 4, AMBER, -1, cv2.LINE_AA)
        # HUD
        cv2.rectangle(fr, (0, 0), (W, 64), (14, 22, 32), -1)
        cv2.putText(fr, f"Measuring a {args.label} in 3D - dimensions in centimetres", (14, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)
        cv2.putText(fr, f"Objectron handheld video (Google, public)  |  3D bounding box  |  frame {k+1}/{len(idxs)}",
                    (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.42, GREY, 1, cv2.LINE_AA)
        # 치수 패널
        cv2.rectangle(fr, (0, H - 42), (W, H), (14, 22, 32), -1)
        cv2.putText(fr, f"{args.label}:  {L*100:.0f} x {Wd*100:.0f} x {Ht*100:.0f} cm   (length x width x height)",
                    (14, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 1, cv2.LINE_AA)
        rendered.append(fr)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        for j, im in enumerate(rendered):
            cv2.imwrite(f"{td}/f{j:04d}.png", im)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
                        "-i", f"{td}/f%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out_mp4)], check=True)
    print(f"wrote {out_mp4} ({out_mp4.stat().st_size//1024}KB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
