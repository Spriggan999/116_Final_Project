"""fit2.py PREFIX SBDIR [minfuel]: regress fuel on fixed counts + chain groups + feature stats."""
import sys, glob, os, numpy as np
pre, sb = sys.argv[1], sys.argv[2]; mn = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8e6
R = []
for err in sorted(glob.glob(f'/dev/shm/fw/log/{pre}_*.err')):
    name = os.path.basename(err)[len(pre)+1:-4]; fp = f'{sb}/{name}/fuel.npy'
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
        g = [ch[0] + ch[5], ch[9], ch[1] + ch[10], ch[3], ch[2] + ch[4], ch[6] + ch[7] + ch[8], ch[11] + ch[12] + ch[13]]
        R.append(dict(name=name, f=f, role=role, fuel=fuel[f], x=[role == 0, role == 1, role == 2, na, cells, cf, mp, c[0], c[1], c[10], c[4]], g=g, fs=c[11:14], fo=ch[1]))
y = np.array([r['fuel'] for r in R]); X = np.array([r['x'] for r in R], float); Gm = np.array([r['g'] for r in R]); FS = np.array([r['fs'] for r in R], float)
ro = np.array([r['role'] for r in R]); sel = y > mn
xn = ['ph0', 'mid', 'last', 'na', 'cells', 'cfull', 'map', 'lk', 'lke', 'tri', 'mscan']; gn = ['base', 'bimu', 'feat', 'chol', 'solve', 'marg', 'drop']
def go(label, A, names, t):
    w, *_ = np.linalg.lstsq(A[sel], t[sel], rcond=None); r = t - A @ w
    print(label, ' '.join(f'{n}={v:.4g}' for n, v in zip(names, w)))
    for k in range(3):
        m = sel & (ro == k); print(f'   role{k} n={m.sum()} sd {r[m].std():.0f} max {r[m].max():.0f} min {r[m].min():.0f}')
    return r
go('fixed+chain1', X, xn, y - Gm.sum(1))
go('fixed+groups', np.hstack([X, Gm]), xn + gn, y)
r = go('fixed+groups+fstats', np.hstack([X, Gm, FS]), xn + gn + ['fu', 'fm2', 'fe'], y)
r2 = go('fixed+chain1+fstats', np.hstack([X, FS]), xn + ['fu', 'fm2', 'fe'], y - Gm.sum(1))
for i in np.argsort(-np.where(sel, r2, -1e9))[:8]: print(R[i]['name'][:22], R[i]['f'], R[i]['role'], 'res %.0f fuel %.0f' % (r2[i], y[i]), X[i, 3:].astype(int), FS[i].astype(int), (Gm[i] / 1e3).astype(int))
print('=== refit: chain (except feat) coefficient 1; feature cost = F0 fu + FM fm2 + FE fe; fixed counts (FXM)')
FO = np.array([r['fo'] for r in R]); t = y - (Gm.sum(1) - FO)
cols = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
A = np.hstack([X[:, cols], FS])
for lab, s_ in [('>mn', sel), ('all>0.3M', y > 0.3e6)]:
    w, *_ = np.linalg.lstsq(A[s_], t[s_], rcond=None); r = t - A @ w
    nm = [xn[c] for c in cols] + ['F0', 'FM', 'FE']
    print(lab, ' '.join(f'{n}={v:.0f}' for n, v in zip(nm, w)))
    for k in range(3):
        m = sel & (ro == k); print(f'   role{k} n={m.sum()} sd {r[m].std():.0f} max {r[m].max():.0f} min {r[m].min():.0f}')
