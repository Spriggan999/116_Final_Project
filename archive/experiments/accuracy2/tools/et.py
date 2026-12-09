import sys, numpy as np
from pathlib import Path
F = Path('/tmp/learned-94445/feeds'); D = Path(sys.argv[1]); grps = sys.argv[2:]
ts = [1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50]
rows = []
for mf in sorted(D.glob('*.mem')):
    s, f = mf.stem.split('__', 1)
    if s not in grps: continue
    n = int((F/s/f/'shape.txt').read_text().split()[0]); g = np.fromfile(F/s/f/'gt.f64').reshape(n, 7)[:, :3]
    M = np.fromfile(mf).reshape(-1, 5, 13); P = M[:, :, :3].mean(1); T = min(len(P), n); e = np.linalg.norm(P[:T] - g[:T], axis=1)
    sp = np.linalg.norm(np.diff(g, axis=0), axis=1) * 20; tm = np.argmax(sp > 0.2) / 20
    rows.append([e[min(int(t * 20), T - 1)] for t in ts] + [np.sqrt(np.mean(e**2)), tm])
r = np.array(rows); print('t(s)   ' + ' '.join(f'{t:5d}' for t in ts) + '  rmse  t_move')
print('mean   ' + ' '.join(f'{v:5.2f}' for v in r.mean(0)))
print('median ' + ' '.join(f'{v:5.2f}' for v in np.median(r, 0)))
