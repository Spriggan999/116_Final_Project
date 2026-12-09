import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/hix/py')
from decomp import *
rows=[]
for p in sorted(Path(sys.argv[1]).glob('*.npy')):
    s,fl=p.stem.split('__'); fd=F/s/fl
    n=1200; E=np.load(p).astype(np.float64); G=np.fromfile(fd/'gt.f64').reshape(n,7)
    e=E[:,:3]; g=G[:,:3]; Rg=qmat(G[:,3:7]); gv=gravity(fd,g,Rg,n); gu=gv/np.linalg.norm(gv)
    d=e-g; dv=d@gu; dh=d-np.outer(dv,gu)
    s_=(e*g).sum()/(e*e).sum()
    # horizontal-only scale and vertical-only scale
    eh=e-np.outer(e@gu,gu); gh=g-np.outer(g@gu,gu); sh=(eh*gh).sum()/(eh*eh).sum()
    ev=e@gu; gvv=g@gu; sv=(ev*gvv).sum()/(ev*ev).sum()
    # speed ratio per 10 s window (path length est / gt)
    L=lambda x: np.linalg.norm(np.diff(x,axis=0),axis=1)
    le,lg=L(e),L(g); win=[le[i*200:(i+1)*200].sum()/lg[i*200:(i+1)*200].sum() for i in range(6)]
    # displacement ratio in 10-s windows (net displacement projection)
    dr=[]
    for i in range(6):
        a,b=i*200,min((i+1)*200,n-1); de=e[b]-e[a]; dg=g[b]-g[a]; dr.append((de@dg)/(dg@dg))
    rows.append((s,fl,np.sqrt((dh**2).sum(1).mean()),np.sqrt((dv**2).mean()),s_,sh,sv,dv.mean(),*win,*dr, np.abs(gvv).max()))
print('set flight  hRMS vRMS scale sH sV vmean | pathratio 0-10..50-60 | dispratio 0-10..50-60 | vert extent')
for r in rows: print('%-16s %-28s'%(r[0][:16],r[1][-28:])+' '.join('%6.3f'%x for x in r[2:]))
A=np.array([r[2:] for r in rows])
print('MEAN'+' '*41+' '.join('%6.3f'%x for x in A.mean(0)))
print('MED '+' '*41+' '.join('%6.3f'%x for x in np.median(A,0)))
ls=np.log(A[:,2]); print('log scale mean %.4f se %.4f  frac>1 %.2f'%(ls.mean(),ls.std()/np.sqrt(len(ls)),(ls>0).mean()))
ls=np.log(A[:,3]); print('log scaleH mean %.4f se %.4f  frac>1 %.2f'%(ls.mean(),ls.std()/np.sqrt(len(ls)),(ls>0).mean()))
