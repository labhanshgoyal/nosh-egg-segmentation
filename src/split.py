"""Leakage-safe 4:1 dev/eval split."""
import argparse, glob, os, random, re
import cv2
import numpy as np
import pandas as pd


def dhash(path):
    g = cv2.resize(cv2.imread(path, 0), (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images")
    p.add_argument("--out", default="experiments/split.csv")
    p.add_argument("--max-dist", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    files = sorted(f for f in glob.glob(f"{a.images}/**/*", recursive=True)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    hashes = [dhash(f) for f in files]
    stems = [re.sub(r"\.rf\..*", "", os.path.basename(f)) for f in files]
    parent = list(range(len(files)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Same source file or near-identical content goes in one group
    for i in range(len(files)):
        for j in range(i):
            if stems[i] == stems[j] or np.sum(hashes[i] != hashes[j]) <= a.max_dist:
                parent[find(i)] = find(j)
    groups = {}
    for i, f in enumerate(files):
        groups.setdefault(find(i), []).append(f)
    order = list(groups.values())
    random.Random(a.seed).shuffle(order)
    rows, n_eval = [], 0
    for g in order:
        split = "eval" if n_eval + len(g) <= round(len(files) / 5) else "dev"
        n_eval += len(g) if split == "eval" else 0
        rows += [(f, split) for f in g]
    df = pd.DataFrame(rows, columns=["path", "split"])
    df.to_csv(a.out, index=False)
    print(df.split.value_counts().to_string(), f"\ngroups: {len(groups)}")


if __name__ == "__main__":
    main()
