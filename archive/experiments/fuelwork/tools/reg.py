"""reg.py PREFIX SBDIR: regress sandbox fuel per frame on host-logged counts (SC + FC lines)."""
import sys, glob, os, numpy as np
pre, sb = sys.argv[1], sys.argv[2]
X, y, meta = [], [], []
for err in sorted(glob.glob(f'/dev/shm/fw/log/{pre}_*.err')):
    name = os.path.basename(err)[len(pre)+1:-4]
    fp = f'{sb}/{name}/fuel.npy'
    if not os.path.exists(fp): continue
    fuel = np.load(fp); sc = {}; fc = {}
    for line in open(err):
        p = line.split()
        if p[0] == 'SC': sc[int(p[1])] = list(map(float, p[2:]))
        elif p[0] == 'FC': fc[int(p[1])] = list(map(float, p[2:]))
    frs = sorted(sc)
    for k, f in enumerate(frs):
        if f not in fc or f >= len(fuel): continue
        s = sc[f]; c = fc[f]; ph, na, cells, mp, det, cf = s[:6]; ch = s[6:]
        last = k + 1 >= len(frs) or sc[frs[k+1]][0] == 0
        role = 0 if ph == 0 else (2 if last else 1)
        X.append([role == 0, role == 1, role == 2, na, cells, cf, mp] + c[:9] + [c[10]] + [sum(ch)]); y.append(fuel[f]); meta.append((name, f, role, ch))
X = np.array(X, float); y = np.array(y)
names = ['ph0', 'mid', 'last', 'na', 'cells', 'cfull', 'map', 'lk', 'lke', 'trk', 'cut', 'mscan', 'mvis', 'mchk', 'mcand', 'nmap', 'tri', 'chain']
def fit(cols, fixchain=True):
    A = X[:, cols]; t = y - (X[:, -1] if fixchain else 0)
    w, *_ = np.linalg.lstsq(A, t, rcond=None); r = t - A @ w
    return w, r
base = [0, 1, 2, 3, 4, 5, 6]
for label, cols in [('base', base), ('+lk', base + [7, 8]), ('+lk+trk', base + [7, 8, 9]), ('+all', base + [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]), ('+lk+tri', base + [7, 8, 16])]:
    w, r = fit(cols)
    print(f'{label:10s} resid sd {r.std():.0f}  max {r.max():.0f}  p99 {np.percentile(r, 99):.0f}  ' + ' '.join(f'{names[c]}={v:.0f}' for c, v in zip(cols, w)))
w, r = fit(base + [7, 8, 9, 10, 11, 12, 13, 14, 15])
o = np.argsort(-r)[:12]
for i in o: print(meta[i][0][:22], meta[i][1], 'role', meta[i][2], 'res %.0f' % r[i], 'fuel %.0f' % y[i], X[i, 3:17].astype(int))
print('--- chain groups free, fit on frames > 1.0M, report on > 1.4M')
G = {'base': [0, 5], 'feat': [1, 10], 'chol': [3], 'solve': [2, 4], 'marg': [6, 7, 8], 'bimu': [9], 'drop': [11, 12, 13]}
CH = np.array([[sum(m[3][k] for k in ks) for ks in G.values()] for m in meta])
sel = y > 1.0e6; hi = y > 1.4e6
for label, cols in [('base', base), ('+lk', base + [7, 8]), ('+all', base + [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]), ('+lk+tri', base + [7, 8, 16])]:
    for free in (False, True):
        A = np.hstack([X[:, cols], CH]) if free else X[:, cols]
        t = y - (0 if free else X[:, -1])
        w, *_ = np.linalg.lstsq(A[sel], t[sel], rcond=None); r = t - A @ w
        print(f'{label:6s} free={free:d} hi n={hi.sum()} resid sd {r[hi].std():.0f} max {r[hi].max():.0f} mean {r[hi].mean():.0f} | ' + ' '.join(f'{v:.3g}' for v in w[-7:] if free))
print('--- top residual high frames (+lk, fixed chain)')
cols = base + [7, 8, 16]; A = X[:, cols]; t = y - X[:, -1]
w, *_ = np.linalg.lstsq(A[sel], t[sel], rcond=None); r = t - A @ w
nm = list(G)
for i in np.argsort(-np.where(hi, r, -1e9))[:15]:
    print(meta[i][0][:20], meta[i][1], 'role', meta[i][2], 'res %.0f fuel %.0f' % (r[i], y[i]), dict(zip(names[3:17], X[i, 3:17].astype(int))), ' '.join(f'{k}={v/1e3:.0f}' for k, v in zip(nm, CH[i]) if v))
print('--- mean residual per flight/role on >1.0M frames (+all, fixed chain)')
cols = base + list(range(7, 17)); A = X[:, cols]; t = y - X[:, -1]
w, *_ = np.linalg.lstsq(A[sel], t[sel], rcond=None); r = t - A @ w
fl = np.array([m[0] for m in meta]); ro = np.array([m[2] for m in meta])
for f in sorted(set(fl)):
    print(f'{f[:26]:26s}', ' '.join(f'r{k}: {r[(fl == f) & (ro == k) & sel].mean()/1e3:+6.0f}k sd {r[(fl == f) & (ro == k) & sel].std()/1e3:4.0f}' for k in range(3)))
