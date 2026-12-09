import sys, numpy as np
from pathlib import Path
F = Path('/tmp/learned-94445/feeds'); D = Path('res/a2dump_p0')
for grp in [['s3-warehouse-dev','s3-warehouse-dev2'],['s3-forest-dev','s3-forest-dev2'],['s3-dev'],['real2-dev']]:
    tot = []; 
    for mf in sorted(D.glob('*.mem')):
        s, f = mf.stem.split('__', 1)
        if s not in grp: continue
        n = int((F/s/f/'shape.txt').read_text().split()[0]); g = np.fromfile(F/s/f/'gt.f64').reshape(n, 7)
        M = np.fromfile(mf).reshape(-1, 5, 13); P = M[:, :, :3].mean(1); T = min(len(P), n); E = P[:T] - g[:T, :3]
        r = [np.sqrt(np.mean(np.sum(E**2,1)))]
        for w in (5, 21, 61):
            k = np.ones(w)/w; S = np.stack([np.convolve(E[:, i], k, 'same') for i in range(3)], 1)
            r.append(np.sqrt(np.mean(np.sum((E-S)[w:-w]**2,1))))
        # frame-to-frame jitter
        r.append(np.sqrt(np.mean(np.sum(np.diff(E,axis=0)**2,1))))
        tot.append(r)
    t = np.array(tot); print(grp, 'rmse %.3f  hf(<0.25s) %.3f hf(<1s) %.3f hf(<3s) %.3f  step-jitter %.4f' % tuple(t.mean(0)))
