import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
P = 's3 f40 sig08 win13 dz26 ds24 cap145 kfp025 sg40 sg40v6 gap20 hf big grow room kfp05 flf f11'.split()
fl = load(P); ix = {m: i for i, m in enumerate(P)}
print(len(fl), 'flights'); print(header())
e5 = evaluate(mean_fuse, fl, list(range(5)))
for m in P[8:]: print(row(m, evaluate(mean_fuse, fl, [ix[m]]), fl, evaluate(mean_fuse, fl, [0])))
print(row('e5', e5, fl))
for sp in P[8:]:
    for rep in [4]:
        idx = [0, 1, 2, 3, ix[sp]]
        print(row('e5 dz26->' + sp, evaluate(mean_fuse, fl, idx), fl, e5))
# regime stats of signals
g = np.array([f.grp for f in fl])
for k in GORDER:
    sp = [np.median(f.S[:, 0, 0]) for f in fl if f.grp == k]; dc = [np.median(f.S[:, 0, 1]) for f in fl if f.grp == k]
    print(f'{k:18s} speed med {np.median(sp):.2f} [{min(sp):.2f},{max(sp):.2f}]  dpf centre med {np.median(dc):.2f} [{min(dc):.2f},{max(dc):.2f}]')
