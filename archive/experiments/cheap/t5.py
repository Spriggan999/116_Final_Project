from sim import *
ref=ate(const()); RG=np.load('RG.npy')
t=np.arange(K)*DT
def follow(Rs,s,lam,sig=0.0,c=C0,p0=np.zeros(3)):
    p=np.broadcast_to(p0,(N,3)).copy(); out=np.zeros_like(P)
    for k in range(K):
        out[:,k]=p; f=Rs[:,k,:,2].copy(); f[:,1]=0
        p=p+DT*(s*np.exp(-0.5*(sig*t[k])**2)*f-lam*(p-c))
    return out
for s in [0.3,0.4,0.5,0.7]:
    for sig in [0.02,0.03,0.05]:
        for lam in [0,0.02]:
            report(ate(follow(RG,s,lam,sig)),f'gyroR s{s} sig{sig} lam{lam}',ref)
