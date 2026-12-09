from imu1 import *
ref=ate(const())
for s0 in [0.9,1.2]:
    for sig,lam in [(0.0,0.0),(0.0,0.02),(0.01,0.01)]:
        report(ate(follow(RT,s0,0.8,sig=sig,lam=lam)),f'RT s0{s0} sig{sig} lam{lam}',ref)
# oracle bias removed gyro
from load import logm
dR=logm(np.einsum('nkji,nkjl->nkil',RT[:,:-1],RT[:,1:]))
b=(W[:,1:]-dR).mean(1)
np.save('bias_true.npy',b/DT)
Wc=W-b[:,None]
R=np.broadcast_to(np.eye(3),(N,3,3)).copy(); RB=np.zeros((N,K,3,3))
for k in range(K):
    if k>0: R=R@expm(Wc[:,k])
    RB[:,k]=R
np.save('RB.npy',RB)
for s0 in [0.9,1.2]:
    for sig,lam in [(0.0,0.0),(0.0,0.02),(0.01,0.01)]:
        report(ate(follow(RB,s0,0.8,sig=sig,lam=lam)),f'RB s0{s0} sig{sig} lam{lam}',ref)
