# shrink.py ESTDIR : displacement ratio sum(de.dg)/sum(dg.dg) per group for window lengths, plus regression on speed
import sys, numpy as np, collections
from pathlib import Path
F=Path('/tmp/learned-94445/feeds')
acc=collections.defaultdict(lambda: collections.defaultdict(lambda:[0.,0.]))
for p in sorted(Path(sys.argv[1]).glob('*.npy')):
    s,fl=p.stem.split('__'); n=1200
    e=np.load(p).astype(float)[:,:3]; g=np.fromfile(F/s/fl/'gt.f64').reshape(n,7)[:,:3]
    for L in (10,40,200,600):
        for a in range(20,n-L,L):   # skip first second
            de=e[a+L]-e[a]; dg=g[a+L]-g[a]
            for grp in (s,'ALL'):
                acc[grp][L][0]+=de@dg; acc[grp][L][1]+=dg@dg
print('group  ratio est/gt for window 0.5s 2s 10s 30s')
for grp,d in acc.items(): print('%-18s'%grp+' '.join('%.4f'%(d[L][0]/d[L][1]) for L in (10,40,200,600)))
