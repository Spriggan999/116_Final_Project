from sim import *
import sys
names=D['names']
def loadvis(dirn,lag):
    T=np.zeros((N,K,3))
    for i in range(N):
        r=np.load(f'{dirn}/{sets[i]}__{names[i]}.npy'); T[i,lag:lag+len(r)]=r[:,:3]
    return T
RG=np.load('RG.npy')
def pipe(T,Rs,mode,s=0.5,tau=0.5,lam=0.0,eps=0.0,Zp=3.0,vmax=1.5,c=C0,kv=0.0):
    p=np.zeros((N,3)); m=np.zeros((N,3)); out=np.zeros_like(P); a=DT/tau
    for k in range(K):
        out[:,k]=p
        dw=np.einsum('nij,nj->ni',Rs[:,k],T[:,k]); dw[:,1]*=kv
        m=m+a*(dw-m)
        nm=np.linalg.norm(m,axis=1,keepdims=True)
        if mode=='A': v=s*m/np.maximum(nm,1e-9)
        elif mode=='C': v=s*m/(nm+eps)
        else:
            v=Zp*m; sp=np.linalg.norm(v,axis=1,keepdims=True); v=v*np.minimum(1,vmax/np.maximum(sp,1e-9))
        p=p+DT*(v-lam*(p-c))
    return out
