import numpy as np, glob, sys
from ana import load, gtpos
SETS={'s3room':['s3-dev'],'normal':['normal-dev'],'agile':['agile-hard-dev'],'rdroom':['rd-room-Ldefault','rd-room-Lnoisy','rd-room-Lfast','rd-room-Lextreme','rd-room-hard','rd-room-xfast','rd-room-Lhard','rd-room-Lfaster'],
      'wh':['s3-warehouse-dev','s4-warehouse'],'forest':['s3-forest-dev']}
def est(a,th,W0=0.3,s0=2.5,lags=(1,2,3)):
    t1,t0,T=a[:,0],a[:,1],a[:,2]; u=a[:,3:6]; dm=a[:,6]; nr=a[:,8]; Di=a[:,9:12]; sdd=a[:,15]
    m=u*(dm/sdd)[:,None]; ok=(nr>=3)&(T>0.1); Vv=m/T[:,None]; Vi=Di/T[:,None]
    sii=svi=svv=0; idx=np.where(ok)[0]
    for L in lags:
        for i,j in zip(idx[L:],idx[:-L]):
            if t1[i]-t1[j]>0.35*L+0.1: continue
            dv=Vv[i]-Vv[j]; di=Vi[i]-Vi[j]
            if di@di<th*th: continue
            sii+=di@di; svi+=dv@di; svv+=dv@dv
    return (sii+W0)/max(svi+W0/s0,1e-9), sii, svi, svv
res={}
for g,ss in SETS.items():
  for st in ss:
    for f in sorted(glob.glob(f'logs/{st}__*.log')):
        if '.tmp' in f: continue
        fl=f.split('__')[1][:-4]; a,ft,gt=load(st,fl)
        if len(a)<20: continue
        t1,t0=a[:,0],a[:,1]; ok=a[:,8]>=3
        dt=np.linalg.norm(gtpos(ft,gt,t1)-gtpos(ft,gt,t0),axis=1)
        k=np.median(dt[ok]/(a[ok,6]/a[ok,15]))
        res.setdefault(g,[]).append((k,a))
for th in ([] if len(sys.argv)>1 else [0,0.1,0.2,0.3,0.4]):
  for W0 in [0.3,1.0]:
    line=f'th {th:.1f} W0 {W0:.1f}: '
    for g,L in res.items():
        r=np.array([np.log(est(a,th,W0)[0]/k) for k,a in L])
        line+=f'{g} {np.exp(np.median(r)):4.2f}/{np.mean(np.abs(r)):4.2f}  '
    print(line,flush=True)
if len(sys.argv)>1:
    th=float(sys.argv[1]); W0=float(sys.argv[2])
    for g,L in res.items():
        if g not in sys.argv[3:]: continue
        for k,a in L: e=est(a,th,W0); print(g, f'true {k:5.2f} est {e[0]:6.2f} sii {e[1]:7.2f} svi {e[2]:7.3f} svv {e[3]:7.3f} rho2 {e[2]**2/max(e[1]*e[3],1e-9):4.2f}')
