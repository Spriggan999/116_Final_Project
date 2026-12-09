import sys, numpy as np
from pathlib import Path
F = Path('/tmp/learned-94445/feeds'); D = Path(sys.argv[1]); grps = sys.argv[2:]
R=[]
for mf in sorted(D.glob('*.mem')):
    s, f = mf.stem.split('__', 1)
    if s not in grps: continue
    n = int((F/s/f/'shape.txt').read_text().split()[0]); g = np.fromfile(F/s/f/'gt.f64').reshape(n, 7)[:, :3]
    M = np.fromfile(mf).reshape(-1, 5, 13); P = M[:, :, :3].mean(1)
    out=[]
    for t in (2.5, 3, 4, 5, 7):
        k=int(t*20); dg=g[k]-g[0]; de=P[k]-P[0]
        out += [np.linalg.norm(de)/max(np.linalg.norm(dg),1e-6), np.linalg.norm(dg)]
    R.append(out); print(f'{f[:30]:30s} ' + ' '.join(f'{out[2*i]:5.2f}({out[2*i+1]:4.1f}m)' for i in range(5)))
R=np.array(R); print('median ratio', np.median(R[:,0::2],0), 'mean', R[:,0::2].mean(0))
