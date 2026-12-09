from common import *
from gp2 import datasets
import itertools
def run(D,cfgs,lam=0.01):
    P,W,B=D['P'],D['W'],D['B']; N,K=P.shape[:2]; C=len(cfgs)
    Wy=W[:,:,1]-B*DT; wa=np.abs(W[:,:,1])/DT; az=-D['A'][...,1]
    psi=np.zeros(N); p=np.zeros((C,N,3)); p[...,1]=C0[1]; se=np.zeros((C,N)); e=np.full(N,0.6)
    sm=np.full((C,N),9.81); mu=np.full((C,N),9.81)
    lp=np.array([c[0] for c in cfgs])[:,None]; hp=np.array([c[1] for c in cfgs])[:,None]; tsc=np.array([c[2] for c in cfgs])[:,None]; lo=np.array([c[3] for c in cfgs])[:,None]
    a=np.tile(tsc,(1,N)); Aend=None
    for k in range(K):
        se+=((p-P[None,:,k])**2).sum(-1); psi=psi+Wy[:,k]
        e=e+(DT/0.25)*(wa[:,k]-e); f=np.clip(1-e,0,1)
        sm=sm+(DT/lp)*(az[None,:,k]-sm); mu=mu+(DT/hp)*(sm-mu); a=a+(DT/20.0)*(np.abs(sm-mu)-a)
        q=np.clip(np.sqrt(a/tsc),lo,1.8)
        s=0.8*f*q
        p[...,0]=p[...,0]*(1-DT*lam)+DT*s*np.sin(psi)+DT*lam*C0[0]; p[...,2]=p[...,2]*(1-DT*lam)+DT*s*np.cos(psi)+DT*lam*C0[2]
    return np.sqrt(se/K), a
D=s3(); dev=np.array(['dev' in s for s in D['sets']]); Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
A4=datasets(('adev',))[0]; Tr=datasets(('tr',))[0]
bands=[(0.3,5.0),(1.0,10.0),(2.0,20.0),(0.5,3.0)]
# calibrate TSC: median end-A over train rooms (q=1 there)
cal={}
for b in bands:
    _,a=run(Tr,[(b[0],b[1],0.14,0.6)]); cal[b]=float(np.median(a[0]))
print('cal',cal)
cfgs=[(b[0],b[1],cal[b]*m,lo) for b in bands for m in [1.0,1.2] for lo in [0.6,1.0]]+[(0.3,5.0,0.14,0.6),(0.3,5.0,1e9,1.0)]
Ed,_=run(Dd,cfgs); Ea,_=run(A4,cfgs)
for i,c in enumerate(cfgs):
    r=[Ed[i][Dd['sets']==s].mean() for s in ['s3-dev','s3-warehouse-dev','s3-forest-dev']]
    print(np.round(c,3),'s3dev rooms/wh/fo',np.round(r,3),'| adev %.3f'%Ea[i].mean(),'| all %.3f'%((Ed[i].sum()+Ea[i].sum())/(len(Ed[i])+len(Ea[i]))),flush=True)
