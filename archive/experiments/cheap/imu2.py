from sim import *
t=np.arange(K)*DT
DEV=np.isin(sets,['s3-dev','s3-warehouse-dev','s3-forest-dev'])
def yaw_follow(s0=0.9,w0=0.8,tw=0.5,sig=0.02,lam=0.02,c=C0,e0=0.6,bias_y=None,feat=1):
    psi=np.zeros(N); p=np.zeros((N,3)); out=np.zeros_like(P); e=np.full(N,e0); a=DT/tw
    for k in range(K):
        out[:,k]=p
        wy=W[:,k,1]-(0 if bias_y is None else bias_y*DT)
        psi=psi+wy
        f=np.stack([np.sin(psi),np.zeros(N),np.cos(psi)],1)
        x=np.abs(W[:,k,1])/DT if feat==1 else np.linalg.norm(W[:,k],axis=1)/DT
        e=e+a*(x-e)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*t[k])**2)
        p=p+DT*(s[:,None]*f-lam*(p-c))
    return out
def rep2(e,label,ref):
    w=report(e,label,ref); 
    return w
