import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/hix/py')
from decomp import *
res={}
ts=[0.25,0.5,1,1.5,2,3,4,5,7.5,10]
B=[]; E0=[]
for p in sorted(Path(sys.argv[1]).glob('*.npy')):
    s,fl=p.stem.split('__'); fd=F/s/fl
    n=1200; E=np.load(p).astype(np.float64); G=np.fromfile(fd/'gt.f64').reshape(n,7)
    e=E[:,:3]; g=G[:,:3]; Rg=qmat(G[:,3:7]); Re=qmat(E[:,3:7]/np.linalg.norm(E[:,3:7],axis=1,keepdims=True))
    gv=gravity(fd,g,Rg,n); gu=gv/np.linalg.norm(gv)
    r={}
    r['ate']=rms(e-g)
    for sc in (1.01,1.02): r['s%.2f'%sc]=rms(sc*e-g)
    # orientation error in c0 per frame
    Rerr=np.einsum('kij,klj->kil',Re,Rg)   # Re Rg^T
    de=np.diff(e,axis=0)
    # full-rotation-corrected displacements
    dc=np.einsum('kji,kj->ki',Rerr[1:],de); ec=np.vstack([0*e[:1],np.cumsum(dc,0)]); r['ate_rotfix']=rms(ec-g)
    # yaw-only corrected
    yaws=[]
    for k in range(n):
        yw,_=swing_twist(Rerr[k],gu); yaws.append(np.radians(yw))
    yaws=np.nan_to_num(np.array(yaws))
    dy=np.array([rodr(gu,-yaws[k+1])@de[k] for k in range(n-1)]); ey=np.vstack([0*e[:1],np.cumsum(dy,0)]); r['ate_yawfix']=rms(ey-g)
    # tilt-only corrected = rotfix then re-add yaw
    # velocity-corrected: replace displacement magnitude? speed-fix: scale de per 1 s window to match gt displacement norm
    dg=np.diff(g,axis=0)
    # direction-fix: keep est magnitudes, gt directions (per 1 s chunk)
    ed=[np.zeros(3)]; 
    for i in range(0,n-1,20):
        a,b=i,min(i+20,n-1); D=e[b]-e[a]; Dg=g[b]-g[a]
        ed.append(ed[-1]+ (Dg/np.linalg.norm(Dg)*np.linalg.norm(D) if np.linalg.norm(Dg)>1e-6 else D))
    idx=list(range(0,n-1,20))+[n-1]; gs=g[idx]; r['ate_dirfix1s']=rms(np.array(ed)-gs)
    em=[np.zeros(3)]
    for i in range(0,n-1,20):
        a,b=i,min(i+20,n-1); D=e[b]-e[a]; Dg=g[b]-g[a]
        em.append(em[-1]+ (D/np.linalg.norm(D)*np.linalg.norm(Dg) if np.linalg.norm(D)>1e-6 else D))
    r['ate_magfix1s']=rms(np.array(em)-gs); r['ate_1s']=rms(e[idx]-gs)
    # startup: replace first T s with truth (shift remaining est trajectory so that it starts at truth at T, rotate to truth orientation at T)
    for T in (1,2,5):
        k=int(T*20); RT=Rg[k]@Re[k].T  # rotate est after k so orientation matches
        e2=e.copy(); e2[:k]=g[:k]; e2[k:]=g[k]+(e[k:]-e[k])@RT.T; r['ate_init%d'%T]=rms(e2-g)
        e3=e.copy(); e3[:k]=g[:k]; e3[k:]=g[k]+(e[k:]-e[k]); r['ate_initpos%d'%T]=rms(e3-g)
    for T in ts: r['e%.2g'%T]=np.linalg.norm(e[int(T*20)-1]-g[int(T*20)-1])
    d=e-g; t=np.arange(n)/20; b=(d*t[:,None]).sum(0)/(t*t).sum()
    # b in gravity-aligned frame with x = initial forward horizontal
    fwd=np.array([0,0,1.])-gu*gu[2]; fwd/=np.linalg.norm(fwd); lat=np.cross(gu,fwd)
    B.append([b@fwd,b@lat,b@gu])
    res[(s,fl)]=r
keys=list(next(iter(res.values())).keys())
import collections
grp=collections.OrderedDict()
for (s,fl),r in res.items(): grp.setdefault(s,[]).append(r)
grp['ALL']=list(res.values())
print('%-18s'%''+' '.join('%8s'%k[-8:] for k in keys))
for s,rs in grp.items(): print('%-18s'%(s[:14]+'(%d)'%len(rs))+' '.join('%8.3f'%np.mean([r[k] for r in rs]) for k in keys))
B=np.array(B); print('vel-bias (fwd,lat,down) mean',B.mean(0),'se',B.std(0)/np.sqrt(len(B)),'mean|.|',np.abs(B).mean(0))
