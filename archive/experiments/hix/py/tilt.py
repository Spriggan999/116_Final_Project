import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/hix/py')
from decomp import *
import collections
est=sys.argv[1]; sets=sys.argv[2:]
G=collections.defaultdict(list)
for p in sorted(Path(est).glob('*.npy')):
    s,fl=p.stem.split('__')
    if sets and s not in sets: continue
    fd=F/s/fl; n=1200; E=np.load(p).astype(float); Gt=np.fromfile(fd/'gt.f64').reshape(n,7)
    Rg=qmat(Gt[:,3:7]); Re=qmat(E[:,3:7]/np.linalg.norm(E[:,3:7],axis=1,keepdims=True))
    gv=gravity(fd,Gt[:,:3],Rg,n); gu=gv/np.linalg.norm(gv)
    # error rotation in current camera frame: Rg^T Re (body-frame error); small-angle vector
    out=[]
    for k in (100,600,1199):
        Rerr=Rg[k].T@Re[k]; w=np.array([Rerr[2,1]-Rerr[1,2],Rerr[0,2]-Rerr[2,0],Rerr[1,0]-Rerr[0,1]])/2
        # gravity in current camera frame (true)
        gc=Rg[k].T@gu
        tilt=w-(w@gc)*gc   # component perpendicular to gravity = tilt error (body frame)
        out.append(np.degrees(tilt))
    G[s].append(np.array(out)); G['ALL'].append(np.array(out))
for s,v in G.items():
    v=np.array(v)  # flights x 3 times x 3
    m=v.mean(0); se=v.std(0)/np.sqrt(len(v))
    print('%-18s n=%3d'%(s,len(v)),' | '.join('t%d: [%s] se [%s]'%(t,' '.join('%+.2f'%x for x in m[i]),' '.join('%.2f'%x for x in se[i])) for i,t in enumerate((5,30,60))))
