"""scaleobs.py [suite] : can the IMU fix the scale in the first T s of a moving start? LS alignment of the (perfect, GT) up-to-scale
camera trajectory with the double-integrated real IMU (GT attitude): unknowns s, v0, g (free 3-vector). Prints s estimate per run."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import ev, diag
suite = sys.argv[1] if len(sys.argv) > 1 else 'rsel2'; grp = sys.argv[2] if len(sys.argv) > 2 else 'mov'
cnt = {}; S = {1: [], 2: [], 3: [], 5: []}
for j in ev.suite(suite):
    if j[0] != grp: continue
    cnt[j[1]] = cnt.get(j[1], 0) + 1
    if cnt[j[1]] > 3: continue
    feed, k = j[2], j[3]
    n, gt, imu, ft, Rci, cfg = diag.load(feed)
    R = diag.q2m(gt[:, 3:]); P = gt[:, :3]
    T = np.array(cfg['T_cam_imu']); pci = T[:3, 3]
    # IMU position in world: p_c - R_wc (R_ci p_imu_in_cam)... use camera position (lever arm ignored)
    row = []
    for Ts in (1, 2, 3, 5):
        m = int(Ts * 20); t0 = ft[k]
        sel = (imu[:, 0] >= t0) & (imu[:, 0] <= ft[k + m])
        I = imu[sel]
        # attitude at each IMU time: nearest frame
        fi = np.clip(np.searchsorted(ft, I[:, 0]) , 0, n - 1)
        Rwi = R[fi] @ Rci            # R_w_c R_c_i
        aw = np.einsum('nij,nj->ni', Rwi, I[:, 1:4])
        dt = np.diff(I[:, 0], prepend=I[0, 0])
        v = np.cumsum(aw * dt[:, None], 0); p = np.cumsum(v * dt[:, None], 0)   # crude double integration from t0
        ti = I[:, 0] - t0
        # at frame times
        A = []; b = []
        for q in range(1, m + 1):
            tq = ft[k + q] - t0; ii = np.searchsorted(I[:, 0], ft[k + q]) - 1
            if ii < 0: continue
            dp = P[k + q] - P[k]
            # s*dp - v0 tq - 0.5 g tq^2 = p_imu(tq)
            for c in range(3):
                r = np.zeros(7); r[0] = dp[c]; r[1 + c] = -tq; r[4 + c] = -0.5 * tq * tq; A.append(r); b.append(p[ii, c])
        x, *_ = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)
        row.append(x[0]); S[Ts].append(x[0])
    sp = np.linalg.norm(P[k + 10] - P[k]) / 0.5
    print(f'{j[1][6:34]:28s} s{k:4d} v {sp:.1f} | s_hat T1 {row[0]:6.2f} T2 {row[1]:6.2f} T3 {row[2]:6.2f} T5 {row[3]:6.2f} |g| ')
for Ts, v in S.items(): v = np.array(v); print(f'T {Ts}s: median s {np.median(v):.2f}  IQR {np.percentile(v,25):.2f}..{np.percentile(v,75):.2f}  frac within 0.7-1.4: {np.mean((v>0.7)&(v<1.4)):.2f}')
