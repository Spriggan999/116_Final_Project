import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
L = 's3 f40 sig08 win13 dz26 ds24 cap145 kfp025'.split()
FL = 'f11 f11f40 f11sig08 f11win13 f11dz26 f11ds24 f11kfp025'.split()
P = L + FL; fl = load(P); ix = {m: i for i, m in enumerate(P)}
e5 = evaluate(mean_fuse, fl, list(range(5))); print(header()); print(row('e5', e5, fl))
for m in FL: print(row(m, evaluate(mean_fuse, fl, [ix[m]]), fl, evaluate(mean_fuse, fl, [ix[m[3:] or 's3']])))
for K in range(2, 8):
    print(row(f'f11 K{K}', evaluate(mean_fuse, fl, [ix[m] for m in FL[:K]]), fl, e5))
print(row('f11 K7 + e8 (15)', evaluate(mean_fuse, fl), fl, e5))
