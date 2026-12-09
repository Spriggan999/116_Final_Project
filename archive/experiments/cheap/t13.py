from imu1 import *
ref=ate(const())
b=np.load('bias_true.npy')*DT
def att(Wc):
    R=np.broadcast_to(np.eye(3),(N,3,3)).copy(); out=np.zeros((N,K,3,3))
    for k in range(K):
        if k>0: R=R@expm(Wc[:,k])
        out[:,k]=R
    return out
for nm,mask in [('fix y only',[0,1,0]),('fix x,z only',[1,0,1])]:
    Rs=att(W-(b*np.array(mask))[:,None])
    report(ate(follow(Rs,0.9,0.8,sig=0.0,lam=0.02)),nm+' s0.9 lam.02',ref)
    report(ate(follow(Rs,0.9,0.8,sig=0.02,lam=0.02)),nm+' s0.9 sig.02 lam.02',ref)
