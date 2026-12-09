"""tilt.py suite grp: initial gravity-direction error at the start frame when estimated from the mean accel of the first N IMU rows
(rotated to the start IMU frame with GT attitude), vs GT world up (assumes GT world z = up)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import ev, diag
suite = sys.argv[1]; grp = sys.argv[2]; cnt = {}; E = {10: [], 20: [], 40: [], 100: [], 200: []}
for j in ev.suite(suite):
    if j[0] != grp: continue
    cnt[j[1]] = cnt.get(j[1], 0) + 1
    if cnt[j[1]] > 4: continue
    feed, k = j[2], j[3]; n, gt, imu, ft, Rci, cfg = diag.load(feed); R = diag.q2m(gt[:, 3:])
    i0 = np.searchsorted(imu[:, 0], ft[k - 1] if k > 0 else ft[0] - 0.05)
    fa = np.clip(np.searchsorted(ft, imu[:, 0]), 0, n - 1); up = np.einsum('nij,jk,nk->ni', R[fa], Rci, imu[:, 1:4]).mean(0); up /= np.linalg.norm(up)
    row = []
    for N in E:
        I = imu[i0:i0 + N]; fi = np.clip(np.searchsorted(ft, I[:, 0]), 0, n - 1)
        aw = np.einsum('nij,jk,nk->ni', R[fi], Rci, I[:, 1:4]).mean(0)   # specific force in GT world
        ang = np.degrees(np.arccos(np.clip(aw @ up / np.linalg.norm(aw), -1, 1))); E[N].append(ang); row.append(ang)
    print(f'{j[1][:34]:34s} s{k:4d} ' + ' '.join(f'N{N} {a:5.1f}' for N, a in zip(E, row)))
for N, v in E.items(): print(f'N {N}: mean {np.mean(v):.1f} deg, median {np.median(v):.1f}, max {np.max(v):.1f}')
