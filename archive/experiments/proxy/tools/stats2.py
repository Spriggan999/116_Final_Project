import sys, numpy as np
from pathlib import Path
for d in sys.argv[1:]:
    for f in sorted(Path(d).iterdir()):
        if not (f/'gt.f64').exists(): continue
        n=int((f/'shape.txt').read_text().split()[0]); g=np.fromfile(f/'gt.f64').reshape(n,7); p=g[:,:3]-g[0,:3]
        v=np.linalg.norm(np.diff(p,axis=0),axis=1); 
        print(f'{Path(d).name:20s} {f.name:34s} path {v.sum():5.1f} m  mean {v.sum()/(n*0.05):.2f} rms {np.sqrt(((v/0.05)**2).mean()):.2f} oRMS {np.sqrt((np.linalg.norm(p,axis=1)**2).mean()):5.2f}')
