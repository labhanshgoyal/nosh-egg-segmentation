"""Task 4: per-egg tracking with constant-velocity Kalman + Hungarian matching."""
import argparse, time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from classical import load_cfg, segment


class Track:
    def __init__(self, tid, c):
        self.id, self.missed, self.hits, self.trail = tid, 0, 1, []
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)
        self.kf.statePost = np.array([[c[0]], [c[1]], [0], [0]], np.float32)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("video")
    a.add_argument("--out", default="results/tracked.mp4")
    a.add_argument("--config", default="configs/default.yaml")
    a.add_argument("--max-dist", type=float, default=80)
    a.add_argument("--max-missed", type=int, default=15)
    a.add_argument("--min-hits", type=int, default=3)
    a = a.parse_args()
    cfg = load_cfg(a.config)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    size = (int(cap.get(3)), int(cap.get(4)))
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    tracks, next_id, n, start = [], 1, 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        masks = segment(frame, cfg)
        cents = [np.argwhere(m).mean(0)[::-1] for m in masks]
        preds = [t.kf.predict()[:2, 0].copy() for t in tracks]
        matched_t, matched_d = set(), set()
        if tracks and masks:
            cost = np.array([[np.linalg.norm(p - c) for c in cents] for p in preds])
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] <= a.max_dist:
                    t = tracks[i]
                    t.kf.correct(cents[j].astype(np.float32).reshape(2, 1))
                    t.missed, t.hits, t.mask = 0, t.hits + 1, masks[j]
                    t.trail.append(tuple(int(v) for v in cents[j]))
                    matched_t.add(i)
                    matched_d.add(j)
        for i, t in enumerate(tracks):
            if i not in matched_t:
                t.missed += 1
        for j, c in enumerate(cents):
            if j not in matched_d:
                t = Track(next_id, c)
                t.mask = masks[j]
                t.trail.append(tuple(int(v) for v in c))
                tracks.append(t)
                next_id += 1
        tracks = [t for t in tracks if t.missed <= a.max_missed]
        for t in tracks:
            if t.missed or t.hits < a.min_hits:
                continue
            col = tuple(int(v) for v in np.random.default_rng(t.id).integers(60, 255, 3))
            sel = t.mask > 0
            frame[sel] = (0.5 * frame[sel] + 0.5 * np.array(col)).astype(np.uint8)
            cv2.polylines(frame, [np.array(t.trail[-30:])], False, col, 2)
            cv2.putText(frame, f"egg {t.id}", t.trail[-1], 0, 0.7, col, 2)
        out.write(frame)
    out.release()
    print(f"frames {n}, ids created {next_id - 1}, FPS {n / (time.time() - start):.1f}")


if __name__ == "__main__":
    main()
