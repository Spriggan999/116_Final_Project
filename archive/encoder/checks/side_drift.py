"""side_drift.py SIDE_DIR [GT_DIR]: within-flight metric-depth SCALE DRIFT of a side file (what matters when the estimator's
IMU fixes the absolute scale). Owner: encteacher.

Per frame: median over cells (where the GT-triangulation oracle has a value) of ln(pred) - ln(gt) = frame scale bias b_k.
Per flight: remove the flight median; report sd of b_k (frame-to-frame), sd of its 1 s moving average (slow drift), and
mean |b_k - b_{k-20}| (change over 1 s). Also the within-frame spread (MAD) after removing b_k (relative-depth quality).
"""
import sys
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split('.')[:2]) >= (2, 3)
GT = Path('/var/tmp/realism-94445/enc/downstream/oracle/side_gt')


def load(p):
    with open(p, 'rb') as f:
        hd = np.fromfile(f, np.int32, 5)
        return np.fromfile(f, np.float16).reshape(hd[1], hd[2], hd[3], hd[4]).astype(np.float32)


def main():
    side = Path(sys.argv[1]); gt = Path(sys.argv[2]) if len(sys.argv) > 2 else GT
    print(f"{'set':18s} {'flights':>7s} {'frame sd':>9s} {'1s-avg sd':>9s} {'|d 1s|':>7s} {'rel MAD':>8s}  frames used")
    for sd in sorted(gt.iterdir()):
        rows = []
        for g in sorted(sd.glob('*.bin')):
            p = side / sd.name / g.name
            if not p.exists():
                continue
            G, P = load(g), load(p)
            n = min(len(G), len(P)); G, P = G[:n, ..., 0], P[:n, ..., 0]
            if P.shape[1:] != G.shape[1:]:
                continue
            m = np.isfinite(G) & np.isfinite(P)
            e = np.where(m, P - G, np.nan)
            cnt = m.reshape(n, -1).sum(1)
            ok = cnt >= 20
            if ok.sum() < 40:
                continue
            b = np.full(n, np.nan); b[ok] = np.nanmedian(e[ok].reshape(ok.sum(), -1), 1)
            mad = np.nanmedian(np.abs(e[ok] - b[ok, None, None]).reshape(ok.sum(), -1), 1) * 1.4826
            bc = b - np.nanmedian(b)
            idx = np.nonzero(ok)[0]
            ma = np.array([np.nanmean(bc[max(0, i - 10):i + 10]) for i in idx])
            d1 = [abs(b[i] - b[i - 20]) for i in idx if i >= 20 and ok[i - 20]]
            rows.append((np.nanstd(bc), np.std(ma), np.mean(d1) if d1 else np.nan, np.mean(mad), ok.sum()))
        if rows:
            r = np.array(rows)
            print(f"{sd.name:18s} {len(r):7d} {np.nanmean(r[:, 0]):9.3f} {np.nanmean(r[:, 1]):9.3f} {np.nanmean(r[:, 2]):7.3f} {np.nanmean(r[:, 3]):8.3f}  {int(r[:, 4].sum())}")


if __name__ == '__main__':
    main()
