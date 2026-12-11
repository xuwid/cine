#!/usr/bin/env python3
"""Video -> 2D body keypoints for cine's motion fitter.

Runs a YOLO pose model (Ultralytics) on every frame, keeps one performer
(the most confident person, then whoever stays closest to them), smooths the
tracks with a One-Euro filter and writes JSON:

  {"fps": 24, "width": 1920, "height": 1080,
   "joints": ["nose", "l_eye", ...],                 # COCO-17 order
   "frames": [[[x, y, conf], ... 17], null, ...]}   # null = nobody found

Usage: python3 mocap.py input.mp4 output.json [--model yolo11s-pose.pt] [--device cpu]
"""
import argparse
import json
import math
import sys

JOINTS = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
          "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]


class OneEuro:
    """One-Euro filter (Casiez et al. 2012): low jitter when slow, low lag when fast."""

    def __init__(self, fps, min_cutoff=1.2, beta=0.02, d_cutoff=1.0):
        self.fps, self.min_cutoff, self.beta, self.d_cutoff = fps, min_cutoff, beta, d_cutoff
        self.x = self.dx = None

    def _alpha(self, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau * self.fps)

    def __call__(self, x):
        if self.x is None:
            self.x, self.dx = x, 0.0
            return x
        dx = (x - self.x) * self.fps
        a_d = self._alpha(self.d_cutoff)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * abs(self.dx))
        self.x = a * x + (1 - a) * self.x
        return self.x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--model", default="yolo11s-pose.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    try:
        import cv2
        from ultralytics import YOLO
    except ImportError:
        sys.exit("cine mocap needs Python packages: pip install ultralytics opencv-python")

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    model = YOLO(a.model)

    raw, prev_c = [], None
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        r = model.predict(img, imgsz=a.imgsz, device=a.device, verbose=False)[0]
        pick = None
        if r.keypoints is not None and len(r.keypoints) > 0:
            kps = r.keypoints.data.cpu().numpy()  # (n, 17, 3)
            best = None
            for k in kps:
                vis = k[:, 2] > 0.3
                if vis.sum() < 5:
                    continue
                c = k[vis, :2].mean(axis=0)
                # keep the same performer: closest to last centre; otherwise the most confident
                score = -float(((c - prev_c) ** 2).sum()) if prev_c is not None else float(k[:, 2].sum())
                if best is None or score > best[0]:
                    best = (score, k, c)
            if best is not None:
                pick, prev_c = best[1].tolist(), best[2]
        raw.append(pick)
        i += 1
        if i % 25 == 0:
            print(f"  mocap: {i}/{total} frames", file=sys.stderr)

    # One-Euro smoothing per joint coordinate; gaps reset the filter
    filt = [[OneEuro(fps), OneEuro(fps)] for _ in JOINTS]
    out = []
    for f in raw:
        if f is None:
            filt = [[OneEuro(fps), OneEuro(fps)] for _ in JOINTS]
            out.append(None)
            continue
        out.append([[round(filt[j][0](x), 2), round(filt[j][1](y), 2), round(c, 3)] for j, (x, y, c) in enumerate(f)])

    with open(a.out, "w") as fh:
        json.dump({"fps": fps, "width": w, "height": h, "joints": JOINTS, "frames": out}, fh)
    found = sum(f is not None for f in out)
    print(f"  mocap: performer found in {found}/{len(out)} frames -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
