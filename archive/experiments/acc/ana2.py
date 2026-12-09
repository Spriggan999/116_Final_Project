import numpy as np, glob, sys
from ana import load, gtpos
D=sys.argv[1]
for st in sys.argv[2:]:
    R=[]
    for f in sorted(glob.glob(f'{D}/{st}__*.log')):
        if '.tmp' in f: continue
        fl=f.split('__')[1][:-4]
        L=[l.split()[1:] for l in open(f) if l.startswith('W ')]; a=np.array(L,float)
        d=f'/tmp/learned-94445/feeds/{st}/{fl}/'
        ft=np.fromfile(d+'frame_times.f64'); gt=np.fromfile(d+'gt.f64').reshape(-1,7)[:,:3]
        t1,t0,T=a[:,0],a[:,1],a[:,2]; u=a[:,3:6]; dm=a[:,6]; nr=a[:,8]; de=a[:,12:15]; sdd=a[:,15]
        dt=np.linalg.norm(gtpos(ft,gt,t1)-gtpos(ft,gt,t0),axis=1)
        ok=nr>=3
        R.append((np.median(dm[ok]/dt[ok]), np.median(np.linalg.norm(de[ok],axis=1)/dt[ok]), np.median((de[ok]*u[ok]).sum(1)/dt[ok]), ok.mean()))
    R=np.array(R); print(st, 'dmeas/true %.2f  |d_filter|/true %.2f  u.d/true %.2f  okfrac %.2f'%tuple(np.median(R,0)))
