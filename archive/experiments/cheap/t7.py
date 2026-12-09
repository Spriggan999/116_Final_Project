from vis import *
T2=loadvis('out_l2',2)
Vt=np.zeros_like(P); Vt[:,2:]=(P[:,2:]-P[:,:-2])/(2*DT)
Vc=np.einsum('nkji,nkj->nki',RT,Vt)
sp=np.linalg.norm(Vc,axis=-1); m=sp>0.3
ue=T2/np.maximum(np.linalg.norm(T2,axis=-1,keepdims=True),1e-12); ut=Vc/np.maximum(sp[...,None],1e-9)
for g,ss in GROUPS.items():
    mm=np.isin(sets,ss)[:,None]&m
    print(g,'mean unit est (cam)',ue[mm].mean(0).round(2),'mean unit true',ut[mm].mean(0).round(2),'cos',np.median((ue*ut).sum(-1)[mm]).round(2))
    mm2=np.isin(sets,ss)[:,None]&(sp<0.15)
    print('   slow frames: mean unit est',ue[mm2].mean(0).round(2), 'frac slow',mm2.sum()/np.isin(sets,ss).sum()/K)
