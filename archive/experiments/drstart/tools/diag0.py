import sys, numpy as np
from drlib import *
suite, b, ph = sys.argv[1], sys.argv[2], int(sys.argv[3])
R = runs(suite, b, ph)
rows = []
for r in R:
    gt, ft, imu, Rci, tci = feed(r['feed']); s = r['skip']; h = r['h']; n = len(h)
    pg, Rg = rebased_gt(gt, s); pg = pg[:n]
    dt = 0.05
    vg = np.gradient(pg[:60], dt, axis=0)
    Re = q2m(h[:, 3:7]); ve = np.einsum('nij,nj->ni', Re, h[:, 7:10])
    a0 = imu_rows(ft, imu, s, 1)[0][:, 1:4]; j = np.mean(np.linalg.norm(a0 - a0.mean(0), axis=1))
    v0 = vg[1]; sp = np.linalg.norm(v0); cosf = v0[2] / max(sp, 1e-9)
    e = lambda k: np.linalg.norm(h[k, :3] - pg[k])
    rows.append((r['group'], r['rec'][:28], s, j, sp, cosf, np.linalg.norm(ve[10]), np.linalg.norm(ve[40]), np.linalg.norm(vg[40]), e(20), e(40), e(100), r['un']))
for x in rows: print('%s %-28s %5d jit %.2f v0 %.2f cosfwd %+.2f | est|v| f10 %.2f f40 %.2f true f40 %.2f | err 1s %.2f 2s %.2f 5s %.2f | rmse %.2f' % x)
A = np.array([x[3:] for x in rows]); g = np.array([x[0] for x in rows])
for G in ['mov', 'sta']:
    m = g == G; mm = m & (A[:, 0] > 1.0)
    print(G, m.sum(), 'MOVdet', mm.sum(), 'mean v0 %.2f cosfwd %.2f (det: %.2f) err5s %.2f rmse %.3f' % (A[m, 1].mean(), A[m, 2].mean(), A[mm, 2].mean() if mm.any() else np.nan, A[m, 8].mean(), A[m, 9].mean()))
