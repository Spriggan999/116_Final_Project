from vis import *
import sys
d=sys.argv[1]
b=np.load('bias_true.npy')
B=np.zeros((N,K,3))
for i in range(N):
    r=np.load(f'{d}/{sets[i]}__{names[i]}.npy'); B[i,1:1+len(r)]=r[:,3:6]
for kk in [200,600,1199]:
    err=B[:,kk]-b
    print('t=%ds'%(kk//20),'rms err xyz',np.sqrt((err**2).mean(0)).round(4), {g:np.sqrt((err[np.isin(sets,ss),1]**2).mean()).round(4) for g,ss in GROUPS.items()})
np.save(d+'_B.npy',B)
from tune1 import summary
t=np.arange(K)*DT
def yawf(Wy,s0=0.8,w0=0.8,tw=0.25,sig=0.02,lam=0.01):
    psi=np.zeros(N); p=np.zeros((N,3)); out=np.zeros_like(P); e=np.full(N,0.6); a=DT/tw
    for k in range(K):
        out[:,k]=p; psi=psi+Wy[:,k]
        e=e+a*(np.abs(W[:,k,1])/DT-e)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*t[k])**2)
        p[:,0]+=DT*(s*np.sin(psi)-lam*(p[:,0]-C0[0])); p[:,2]+=DT*(s*np.cos(psi)-lam*(p[:,2]-C0[2])); p[:,1]+=DT*(-lam*(p[:,1]-C0[1]))
    return out
ref=ate(const())
Wy0=W[:,:,1]; Wyc=W[:,:,1]-B[:,:,1]*DT
report(ate(yawf(Wy0)),'raw',ref)
for sig in [0.02,0.01,0.0]:
    report(ate(yawf(Wyc,sig=sig)),f'online-bias sig{sig}',ref)
report(ate(yawf(W[:,:,1]-b[:,1:2]*DT,sig=0.0)),'oracle bias sig0',ref)
