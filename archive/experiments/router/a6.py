import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
L = 's3 f40 sig08 win13 dz26'.split()
FL = 'f11 f11f40 f11dz26 f11kfp025 f11grid f11out18 f11sg40 f11hf f11cap105 f11cap115 f11cap12 f11hub15 f11win13 f11sig08'.split()
P = L + FL; fl = load(P); ix = {m: i for i, m in enumerate(P)}
I = lambda ms: [ix[m] for m in ms]
e5 = evaluate(mean_fuse, fl, list(range(5))); f1 = evaluate(mean_fuse, fl, [ix['f11']]); print(header()); print(row('e5', e5, fl))
for m in FL[6:12]: print(row(m, evaluate(mean_fuse, fl, [ix[m]]), fl, f1))
for nm, ms in [('chaos5', 'f11 f11cap105 f11cap115 f11cap12 f11hub15'), ('chaos4+sg', 'f11 f11cap105 f11cap115 f11cap12 f11sg40'),
               ('r5a', 'f11 f11f40 f11sig08 f11win13 f11dz26'), ('mix5', 'f11 f11cap115 f11f40 f11dz26 f11sg40'),
               ('mix6', 'f11 f11cap115 f11f40 f11dz26 f11sg40 f11cap105'), ('mix6b', 'f11 f11cap115 f11f40 f11dz26 f11sg40 f11kfp025'),
               ('chaos6', 'f11 f11cap105 f11cap115 f11cap12 f11hub15 f11sg40'), ('all14', ' '.join(FL))]:
    print(row(nm, evaluate(mean_fuse, fl, I(ms.split())), fl, e5))
