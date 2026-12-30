"""Task 3: metrics against SAM masks, worst-case panels, experiment log."""
import argparse, datetime, os
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from classical import load_cfg, segment, union


def boundary_f1(p, g, tol=3):
    k = np.ones((3, 3), np.uint8)
    pe, ge = (cv2.morphologyEx(x.astype(np.uint8), cv2.MORPH_GRADIENT, k) > 0 for x in (p, g))
    if not pe.any() or not ge.any():
        return float(pe.any() == ge.any())
    d = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    prec = (pe & (cv2.dilate(ge.astype(np.uint8), d) > 0)).sum() / pe.sum()
    rec = (ge & (cv2.dilate(pe.astype(np.uint8), d) > 0)).sum() / ge.sum()
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def scores(p, g):
    tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
    empty = tp + fp + fn == 0
    return dict(iou=1.0 if empty else tp / (tp + fp + fn),
                dice=1.0 if empty else 2 * tp / (2 * tp + fp + fn),
                precision=tp / (tp + fp) if tp + fp else float(fn == 0),
                recall=tp / (tp + fn) if tp + fn else float(fp == 0),
                bf1=boundary_f1(p, g))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--split", default="experiments/split.csv")
    a.add_argument("--gt", default="results/sam")
    a.add_argument("--subset", default="dev", choices=["dev", "eval"])
    a.add_argument("--config", default="configs/default.yaml")
    a.add_argument("--note", default="", help="what changed and why")
    a = a.parse_args()
    cfg = load_cfg(a.config)
    df = pd.read_csv(a.split)
    rows, panels = [], []
    for path in df[df.split == a.subset].path:
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path)
        gt = cv2.imread(f"{a.gt}/{name}.png", 0)
        if gt is None:
            raise SystemExit(f"missing ground truth for {name}")
        masks = segment(img, cfg)
        pred, gt = union(masks, img.shape) > 0, gt > 0
        n_gt = cv2.connectedComponents(gt.astype(np.uint8))[0] - 1
        rows.append(dict(name=name, **scores(pred, gt), count_err=len(masks) - n_gt,
                         brightness=img.mean(), egg_area=gt.mean()))
        err = img.copy()
        err[pred & ~gt] = (0, 0, 255)
        err[~pred & gt] = (255, 0, 0)
        panels.append((rows[-1]["iou"], name, np.hstack([
            img, cv2.cvtColor(gt.astype(np.uint8) * 255, 8),
            cv2.cvtColor(pred.astype(np.uint8) * 255, 8), err])))
    r = pd.DataFrame(rows)
    out = f"results/{a.subset}"
    os.makedirs(f"{out}/worst", exist_ok=True)
    r.to_csv(f"{out}/per_image.csv", index=False)
    for iou, name, panel in sorted(panels, key=lambda x: x[0])[:8]:
        cv2.imwrite(f"{out}/worst/{iou:.2f}_{name}.jpg", panel)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
    ax[0].hist(r.iou, bins=10, range=(0, 1))
    ax[0].set(xlabel="IoU", ylabel="images")
    for x, col in zip(ax[1:], ["brightness", "egg_area"]):
        x.scatter(r[col], r.iou)
        x.set(xlabel=col, ylabel="IoU")
    fig.tight_layout()
    fig.savefig(f"{out}/plots.png", dpi=150)
    mean = r[["iou", "dice", "precision", "recall", "bf1"]].mean().round(4)
    mean["count_mae"] = r.count_err.abs().mean().round(3)
    print(mean.to_string())
    log = "experiments/log.csv"
    pd.DataFrame([dict(time=datetime.datetime.now().isoformat(timespec="seconds"),
                       subset=a.subset, note=a.note, **mean, params=str(cfg))]
                 ).to_csv(log, mode="a", index=False, header=not os.path.exists(log))


if __name__ == "__main__":
    main()
