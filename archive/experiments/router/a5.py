import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
L = 's3 f40 sig08 win13 dz26'.split()
FL = 'f11 f11f40 f11sig08 f11win13 f11dz26 f11ds24 f11kfp025 f11out18 f11vp4 f11f28 f11grid f11kfp05 f11c10 flf sg40 hf kfp05'.split()
P = L + FL; fl = load(P); ix = {m: i for i, m in enumerate(P)}
e5 = evaluate(mean_fuse, fl, list(range(5))); f1 = evaluate(mean_fuse, fl, [ix['f11']]); print(header()); print(row('e5', e5, fl))
for m in FL[7:13]: print(row(m, evaluate(mean_fuse, fl, [ix[m]]), fl, f1))
# greedy forward selection over f11-type members, objective: 0.5*SL/SL0 + 0.5*ALL/ALL0 (relative)
cand = [m for m in FL if m.startswith('f11')]
_, sl0, _ = score(e5, fl); a0 = e5.mean()
J = lambda v: 0.5 * score(v, fl)[1] / sl0 + 0.5 * v.mean() / a0
sel = []
for step in range(7):
    best = None
    for m in cand:
        if m in sel: continue
        v = evaluate(mean_fuse, fl, [ix[x] for x in sel + [m]]); j = J(v)
        if best is None or j < best[0]: best = (j, m, v)
    sel.append(best[1]); print(row(f'greedy K{len(sel)} +{best[1]}', best[2], fl, e5), f'J {best[0]:.3f}')
