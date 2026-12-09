"""side_stats.py SIDE_DIR [GT_SIDE_DIR] : how good is a side file's depth where the GT-triangulation oracle (oracle/side_gt) has a value?

Per set: per-flight median ln-depth error (bias): mean, sd over flights, mean |bias|; within-flight spread (1.4826 MAD of the error
after removing the flight bias); AbsRel; and the same for a constant-depth guess (the estimator's default prior uses about e^1 m ...
here: the best constant per SET, which is generous to the constant). The estimator needs |per-flight bias| < ~0.1-0.15.
"""
import os, sys
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh"
ROOT = Path(__file__).resolve().parents[1]


def load(p):
    with open(p, 'rb') as f:
        hd = np.fromfile(f, np.int32, 5); a = np.fromfile(f, np.float16).reshape(hd[1], hd[2], hd[3], hd[4]).astype(np.float32)
    return a


def stats(side, gt_dir=ROOT / 'oracle' / 'side_gt', sets=None):
    rows = []
    for sd in sorted(Path(gt_dir).iterdir()):
        if sets and sd.name not in sets: continue
        B, S, A, C = [], [], [], []
        for g in sorted(sd.glob('*.bin')):
            p = Path(side) / sd.name / g.name
            if not p.exists(): continue
            G, P = load(g), load(p)
            n = min(len(G), len(P)); G, P = G[:n], P[:n]
            if P.shape[1:3] != G.shape[1:3]:
                ry, rx = G.shape[1] // P.shape[1], G.shape[2] // P.shape[2]; P = np.repeat(np.repeat(P, ry, 1), rx, 2)
            m = np.isfinite(G[..., 0]) & np.isfinite(P[..., 0])
            if m.sum() < 50: continue
            e = P[..., 0][m] - G[..., 0][m]; b = float(np.median(e))
            B.append(b); S.append(1.4826 * float(np.median(np.abs(e - b)))); A.append(float(np.mean(np.abs(np.expm1(e))))); C.append(float(np.median(G[..., 0][m])))
        if not B: continue
        B, C = np.array(B), np.array(C)
        rows.append((sd.name, len(B), B.mean(), B.std(), np.abs(B).mean(), float(np.mean(S)), float(np.mean(A)), float(np.abs(C - np.median(C)).mean()), float(C.std())))
    return rows


if __name__ == '__main__':
    r = stats(sys.argv[1], *( [sys.argv[2]] if len(sys.argv) > 2 else []))
    print(f"{'set':18s} flights  bias mean   bias sd  mean|bias|  spread in flight  AbsRel   | constant depth: mean|bias|  sd")
    for x in r:
        print(f"{x[0]:18s} {x[1]:5d}   {x[2]:+.3f}     {x[3]:.3f}    {x[4]:.3f}       {x[5]:.3f}          {x[6]:.3f}    |      {x[7]:.3f}               {x[8]:.3f}")
