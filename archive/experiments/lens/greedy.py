#!/usr/bin/env python3
"""greedy.py SETGROUP K START CANDS... : forward selection of ensemble members (offline mean), objective mean RMSE"""
import sys, numpy as np
sys.path.insert(0, '/var/tmp/lens-94445')
import lens
grp, K, start, cands = sys.argv[1], int(sys.argv[2]), sys.argv[3].split('+'), sys.argv[4:]
fl = lens.flights([grp])
G = [lens.gt(d) for s, d in fl]
P = {c: [np.load(lens.EST / c / f'{s}__{d.name}.npy') for s, d in fl] for c in set(cands + start)}
cls = np.array([lens.CLASS(s) for s, d in fl])
def score(members):
    r = np.array([lens.rmse(np.mean([P[m][i] for m in members], 0), G[i]) for i in range(len(fl))])
    return r
sel = list(start); base = score(sel)
print('start', sel, f'{base.mean():.3f}')
for k in range(len(sel), K):
    best = None
    for c in [c for c in cands if c not in sel]:
        r = score(sel + [c])
        if best is None or r.mean() < best[1].mean(): best = (c, r)
    sel.append(best[0]); r = best[1]
    print(k + 1, '+'.join(sel), f'ALL {r.mean():.3f}', ' '.join(f'{c} {r[cls==c].mean():.3f}' for c in ['s3', 'rd', 'stage2']), f'better {(r<base).sum()}/{len(r)}')
