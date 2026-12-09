import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
exec(open('a3.py').read().split('for idx, nm')[0].split('fl = load(P)')[1])
sets = {'e5': 's3 f40 sig08 win13 dz26', 'r5a': 'f11 f11f40 f11sig08 f11win13 f11dz26', 'mix6b': 'f11 f11cap115 f11f40 f11dz26 f11sg40 f11kfp025'}
allm = sorted(set(' '.join(sets.values()).split())); fl = load(allm); ix = {m: i for i, m in enumerate(allm)}
e5 = evaluate(mean_fuse, fl, [ix[m] for m in sets['e5'].split()])
nres = np.array([[f.S[-1, k, 4] for k in range(len(allm))] for f in fl]); print('flights with any reset:', (nres.sum(1) > 0).sum(), 'resets total', nres.sum())
def resetw(T, g):
    def f(X, S):
        r = S[:, :, 4]; W = np.ones(r.shape); 
        for k in range(r.shape[1]):
            ch = np.flatnonzero(np.diff(r[:, k]) > 0) + 1
            for c in ch: W[c:c + T, k] = g
        return wmean(X, W)
    return f
print(header())
for nm, ms in sets.items():
    idx = [ix[m] for m in ms.split()]; ref = evaluate(mean_fuse, fl, idx); print(row(nm, ref, fl, e5))
    for tau in [50, 100, 300]: print(row(f'{nm} cons{tau}', evaluate(consist(1, tau, 'pos', 2), fl, idx), fl, ref))
    print(row(f'{nm} reset200 .2', evaluate(resetw(200, 0.2), fl, idx), fl, ref))
