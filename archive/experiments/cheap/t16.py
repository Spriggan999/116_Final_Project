from vis import *
ref=ate(const()); t=np.arange(K)*DT
T2=loadvis('out_l2',2)
def combo(T,Rs,s0=0.9,w0=0.8,beta=0.5,tauv=0.5,sig=0.02,lam=0.02,c=C0,tw=0.5):
    p=np.zeros((N,3)); out=np.zeros_like(P); e=np.full(N,0.6); a=DT/tw; m=np.zeros((N,3)); av=DT/tauv
    for k in range(K):
        out[:,k]=p
        e=e+a*(np.abs(W[:,k,1])/DT-e)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*t[k])**2)
        u=T[:,k]/np.maximum(np.linalg.norm(T[:,k],axis=1,keepdims=True),1e-12)
        m=m+av*(u-m)
        d=np.array([0,0,1.])+beta*m
        d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-9)
        f=np.einsum('nij,nj->ni',Rs[:,k],d); f[:,1]=0
        p=p+DT*(s[:,None]*f-lam*(p-c))
    return out
for beta in [0,0.5,1.0,2.0]:
    for tauv in [0.25,1.0]:
        report(ate(combo(T2,RG,beta=beta,tauv=tauv)),f'combo beta{beta} tauv{tauv}',ref)
