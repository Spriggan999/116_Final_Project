# scac.py ESTDIR SET... : autocorrelation of local log scale (2-s step length ratio) at lags 1..5 windows, slow flights
import sys, numpy as np, json
from pathlib import Path
F=Path('/tmp/learned-94445/feeds'); E=Path(sys.argv[1]); SP=json.load(open('/var/tmp/realism-94445/hiy/speeds.json'))
L=int(sys.argv[2]); ac={k:[] for k in range(1,8)}; allr=[]
for s in sys.argv[3:]:
    for fd in sorted((F/s).iterdir()):
        p=E/(s+'__'+fd.name+'.npy')
        if not p.exists() or SP[s+'__'+fd.name]>=0.45: continue
        e=np.load(p).astype(float)[:,:3]; g=np.fromfile(fd/'gt.f64').reshape(1200,7)[:,:3]
        idx=np.arange(20,1200-L,L); de=e[idx+L]-e[idx]; dg=g[idx+L]-g[idx]
        le=np.linalg.norm(de,axis=1); lg=np.linalg.norm(dg,axis=1); ok=lg>0.05*L/20
        r=np.where(ok,np.log(np.maximum(le,1e-3)/np.maximum(lg,1e-3)),np.nan); r=r-np.nanmean(r); allr+=list(r[ok])
        for k in ac:
            a,b=r[:-k],r[k:]; m=np.isfinite(a)&np.isfinite(b)
            if m.sum()>3: ac[k].append((a[m]*b[m]).mean()/np.nanvar(r))
print('L=%d frames, within-flight sd of log scale %.3f; autocorr by lag (windows):'%(L,np.std(allr)),' '.join('%d:%.2f'%(k,np.mean(v)) for k,v in ac.items()))
