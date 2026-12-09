"""spd.py BINHASH SETGLOB...: est/gt displacement ratio over 1 s windows, binned by true speed (pooled per set)."""
import sys, glob, numpy as np, os
h = sys.argv[1]
for pat in sys.argv[2:]:
    num = {}; den = {}
    for ef in glob.glob(f'/var/tmp/realism-94445/accuracy2/est/{h}/{pat}.f64'):
        base = os.path.basename(ef)[:-4]
        import re
        if re.search(r'__s[0-9]+$', base): continue
        s, f = base.split('__'); F = f'/tmp/learned-94445/feeds/{s}/{f}'
        if not os.path.exists(F): F = f'/var/tmp/realism-94445/real/feeds/{s}/{f}'
        n = int(open(F + '/shape.txt').read().split()[0]); g = np.fromfile(F + '/gt.f64').reshape(n, 7)[:, :3]; e = np.fromfile(ef).reshape(n, -1)[:, :3]
        W = 20; dg = np.linalg.norm(g[W:] - g[:-W], axis=1); de = np.linalg.norm(e[W:] - e[:-W], axis=1)
        for lo, hi in ((0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.2), (2.2, 9)):
            m = (dg >= lo) & (dg < hi); num[lo] = num.get(lo, 0) + de[m].sum(); den[lo] = den.get(lo, 0) + dg[m].sum()
    print(f'{pat:28s} ' + '  '.join(f'{lo:.1f}+: {num[lo] / den[lo]:.3f}' if den.get(lo, 0) > 0 else f'{lo:.1f}+:   -  ' for lo in sorted(num)))
