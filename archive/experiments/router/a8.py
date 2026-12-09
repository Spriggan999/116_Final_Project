import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
V = ['', 'f40', 'sig08', 'win13', 'dz26']
fam = {'s3': ['s3'] + V[1:], 'flf': ['flf'] + ['flf' + v for v in V[1:]], 'f13': ['f13'] + ['f13' + v for v in V[1:]], 'f11': ['f11'] + ['f11' + v for v in V[1:]]}
allm = [m for v in fam.values() for m in v]; fl = load(allm); ix = {m: i for i, m in enumerate(allm)}
e5 = evaluate(mean_fuse, fl, [ix[m] for m in fam['s3']]); print(header())
for k, ms in fam.items():
    singles = [evaluate(mean_fuse, fl, [ix[m]]).mean() for m in ms]
    print(k, 'singles', ' '.join(f'{s:.3f}' for s in singles), 'mean %.3f' % np.mean(singles))
    print(row(k + ' K5', evaluate(mean_fuse, fl, [ix[m] for m in ms]), fl, e5))
