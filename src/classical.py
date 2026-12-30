"""Task 2: classical egg segmentation. Returns one mask per egg."""
import cv2
import numpy as np
import yaml


def load_cfg(path="configs/default.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def preprocess(img, c):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(c["clahe_clip"], (8, 8)).apply(lab[..., 0])
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return cv2.GaussianBlur(img, (c["blur"], c["blur"]), 0)


def colour_mask(img, c):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = np.zeros(img.shape[:2], np.uint8)
    for k in ("white", "brown"):
        m |= cv2.inRange(hsv, np.array(c[k]["lo"]), np.array(c[k]["hi"]))
    return m


def clean(m, c):
    el = lambda k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, el(c["open_k"]))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, el(c["close_k"]))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cv2.drawContours(np.zeros_like(m), cnts, -1, 255, -1)


def split_touching(m, c):
    n, comps = cv2.connectedComponents(m)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    seeds = np.zeros_like(m)
    for i in range(1, n):
        d = np.where(comps == i, dist, 0)
        seeds[d > c["watershed_peak"] * d.max()] = 255
    k, markers = cv2.connectedComponents(seeds)
    markers += 1
    markers[(m > 0) & (seeds == 0)] = 0
    markers = cv2.watershed(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), markers)
    return [((markers == i) & (m > 0)).astype(np.uint8) * 255 for i in range(2, k + 1)]


def is_egg(m, c):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return False
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    if len(cnt) < 5 or not c["min_area_frac"] < area / m.size < c["max_area_frac"]:
        return False
    if area / cv2.contourArea(cv2.convexHull(cnt)) < c["min_solidity"]:
        return False
    ell = cv2.fitEllipse(cnt)
    short, long = sorted(ell[1])
    if long / max(short, 1) > c["max_aspect"]:
        return False
    e = np.zeros_like(m)
    cv2.ellipse(e, ell, 255, -1)
    return np.sum((e > 0) & (m > 0)) / np.sum((e > 0) | (m > 0)) >= c["min_ellipse_iou"]


def refine(img, m, c):
    k = np.ones((15, 15), np.uint8)
    g = np.full(m.shape, cv2.GC_BGD, np.uint8)
    g[cv2.dilate(m, k) > 0] = cv2.GC_PR_BGD
    g[m > 0] = cv2.GC_PR_FGD
    g[cv2.erode(m, k) > 0] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(img, g, None, bg, fg, c["grabcut_iters"], cv2.GC_INIT_WITH_MASK)
    return np.isin(g, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8) * 255


def segment(img, c):
    pre = preprocess(img, c)
    masks = [m for m in split_touching(clean(colour_mask(pre, c), c), c) if is_egg(m, c)]
    if c["grabcut_iters"]:
        masks = [refine(img, m, c) for m in masks]
    return masks


def union(masks, shape):
    out = np.zeros(shape[:2], np.uint8)
    for m in masks:
        out |= m
    return out
