from t25 import *
from vis import loadvis
T2=loadvis('out_l2',2)
fw=np.maximum(Vc[...,2],0)
def ema(x,tau):
    y=np.zeros_like(x); a=DT/tau; y[:,0]=x[:,0]
    for k in range(1,K): y[:,k]=y[:,k-1]+a*(x[:,k]-y[:,k-1])
    return y
# prior speed series
e=np.zeros((N,K)); ee=np.full(N,0.6)
for k in range(K): ee=ee+0.2*(np.abs(W[:,k,1])/DT-ee); e[:,k]=ee
prior=0.8*np.clip(1-e/1.0,0,1)
for tau in [5,20]:
    sc=ema(prior,tau)/np.maximum(ema(fw,tau),1e-3)
    report(ate(runx(Wy,speed=fw*sc)),f'true fwd profile, scaled to prior mean tau{tau}',ref)
vz=np.maximum(T2[...,2],0)
for sm in [0.1,0.25,0.5]:
    vzs=ema(vz,sm)
    for tau in [5,20,1e9]:
        sc=ema(prior,tau)/np.maximum(ema(vzs,tau),1e-6) if tau<1e8 else None
        if sc is None: continue
        report(ate(runx(Wy,speed=np.minimum(vzs*sc,2.0))),f'vision tz sm{sm} scaled tau{tau}',ref)
print('corr vision tz vs true fwd', np.corrcoef(ema(vz,0.25)[:,20:].ravel(),fw[:,20:].ravel())[0,1], ' prior corr', np.corrcoef(prior[:,20:].ravel(),fw[:,20:].ravel())[0,1])
