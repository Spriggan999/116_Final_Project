from sim import *
RG=np.load('RG.npy')
t=np.arange(K)*DT
def follow(Rs,s0,w0,tw=0.5,sig=0.03,lam=0.02,c=C0,pw=1.0):
    p=np.zeros((N,3)); out=np.zeros_like(P); e=np.full(N,0.6); a=DT/tw
    for k in range(K):
        out[:,k]=p; f=Rs[:,k,:,2].copy(); f[:,1]=0
        e=e+a*(np.abs(W[:,k,1])/DT-e)
        s=s0*np.clip(1-e/w0,0,1)**pw
        p=p+DT*((s*np.exp(-0.5*(sig*t[k])**2))[:,None]*f-lam*(p-c))
    return out
