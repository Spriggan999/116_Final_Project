import numpy as np
from pathlib import Path
F = Path('/tmp/learned-94445/feeds'); D = Path('res/a2dump_p0')
for grp in [['s3-warehouse-dev','s3-warehouse-dev2'],['s3-forest-dev','s3-forest-dev2'],['s3-dev'],['real2-dev'],['r3-v7f-dev','r3-v8f-dev']]:
    a=m=0; C=[]
    for mf in sorted(D.glob('*.mem')):
        s, f = mf.stem.split('__', 1)
        if s not in grp: continue
        n = int((F/s/f/'shape.txt').read_text().split()[0]); g = np.fromfile(F/s/f/'gt.f64').reshape(n, 7)[:, :3]
        M = np.fromfile(mf).reshape(-1, 5, 13)[:, :, :3]; T=min(len(M),n); E = M[:T] - g[:T, None]
        if not np.isfinite(E).all(): continue
        Em = E.mean(1); a1 = np.mean(np.sum(Em**2,1)); m1 = np.mean(np.sum(E**2,2))
        a+=a1; m+=m1
        # mean pairwise correlation of member error vectors
        Ec = E.reshape(T, 5*3)
        cs=[np.sum(E[:,i]*E[:,j])/np.sqrt(np.sum(E[:,i]**2)*np.sum(E[:,j]**2)) for i in range(5) for j in range(i+1,5)]
        C.append(np.mean(cs))
    i2 = (m - a) * 5 / 4; c2 = a - i2 / 5
    print(grp, 'member mse %.3f mean-of-5 mse %.3f -> common %.3f indep %.3f (common share of ensemble mse %.2f) mean pair corr %.2f' % (m, a, c2, i2, c2 / a, np.mean(C)))
