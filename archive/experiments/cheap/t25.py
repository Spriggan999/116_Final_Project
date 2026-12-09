from tune2 import *
from load import logm
ref=ate(const())
B=np.load('Bsat.npy'); Wy=W[:,:,1]-B*DT
dR=np.zeros((N,K,3)); dR[:,1:]=logm(np.einsum('nkji,nkjl->nkil',RT[:,:-1],RT[:,1:]))
Vt=np.zeros_like(P); Vt[:,:-1]=(P[:,1:]-P[:,:-1])/DT
Vc=np.einsum('nkji,nkj->nki',RT,Vt)
def runx(Wy,speed=None,s0=0.8,w0=1.0,tw=0.25,sig=0.005,lam=0.01,horiz_true=False):
    psi=np.zeros(N); p=np.zeros((N,3)); out=np.zeros_like(P); e=np.full(N,0.6); a=DT/tw
    for k in range(K):
        out[:,k]=p; psi=psi+Wy[:,k]
        e=e+a*(np.abs(W[:,k,1])/DT-e)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*t[k])**2) if speed is None else speed[:,k]
        if horiz_true:
            f=RT[:,k,:,2].copy(); f[:,1]=0; f/=np.linalg.norm(f,axis=1,keepdims=True); 
        else: f=np.stack([np.sin(psi),0*psi,np.cos(psi)],1)
        p=p+DT*(s[:,None]*f-lam*(p-C0))
    return out
report(ate(runx(Wy)),'model',ref)
report(ate(runx(dR[...,1])),'true cam-y rate integration',ref)
report(ate(runx(Wy,horiz_true=True)),'true horizontal nose',ref)
report(ate(runx(Wy,speed=np.maximum(Vc[...,2],0),lam=0)),'true fwd speed',ref)
report(ate(runx(Wy,speed=np.linalg.norm(Vt,axis=-1),lam=0)),'true |v|',ref)
report(ate(runx(Wy,speed=np.maximum(Vc[...,2],0),lam=0,horiz_true=True)),'true fwd speed + true nose',ref)
