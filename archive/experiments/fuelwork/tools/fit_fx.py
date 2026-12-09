"""fit_fx.py PREFIX SBDIR: fit the pre-chain fixed-work model (role consts + counts), chain coefficient 1."""
import sys, numpy as np
sys.argv += []
exec(open('/var/tmp/realism-94445/fuelwork/tools/reg.py').read().split("names = [")[0])
names = ['ph0', 'mid', 'last', 'na', 'cells', 'cfull', 'map', 'lk', 'lke', 'trk', 'cut', 'mscan', 'mvis', 'mchk', 'mcand', 'nmap', 'tri', 'chain']
sel = y > float(sys.argv[3]) if len(sys.argv) > 3 else y > 0.8e6
t = y - X[:, -1]
ro = X[:, :3].argmax(1)
for label, cols in [('old', [0, 1, 2, 3, 4, 5, 6]), ('cnt', [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 16]), ('cnt-na', [0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 16])]:
    A = X[:, cols]; w, *_ = np.linalg.lstsq(A[sel], t[sel], rcond=None); r = t - A @ w
    print(label, ' '.join(f'{names[c]}={v:.0f}' for c, v in zip(cols, w)))
    for k in range(3):
        m = sel & (ro == k); print(f'   role{k} n={m.sum()} sd {r[m].std():.0f} p99.9 {np.percentile(r[m], 99.9):.0f} max {r[m].max():.0f} min {r[m].min():.0f}')
