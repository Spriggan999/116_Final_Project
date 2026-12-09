from sim import *
ref=ate(const())
def gyro_att(bias=None):
    R=np.broadcast_to(np.eye(3),(N,3,3)).copy(); out=np.zeros((N,K,3,3))
    for k in range(K):
        if k>0:
            w=W[:,k] - (0 if bias is None else bias*DT)
            R=R@expm(w)
        out[:,k]=R
    return out
RG=gyro_att()
np.save('RG.npy',RG)
# heading error stats
def yaw_err(Rs):
    f=Rs[...,:,2].copy(); ft=RT[...,:,2].copy()
    a=np.arctan2(f[...,0],f[...,2])-np.arctan2(ft[...,0],ft[...,2]); a=(a+np.pi)%(2*np.pi)-np.pi
    return np.abs(a)
ye=yaw_err(RG); print('yaw err deg at 10s,30s,60s', np.degrees(np.median(ye[:,200])),np.degrees(np.median(ye[:,600])),np.degrees(np.median(ye[:,-1])))
def follow(Rs,s,lam,c=C0):
    p=np.zeros((N,3)); out=np.zeros_like(P)
    for k in range(K):
        out[:,k]=p; f=Rs[:,k,:,2].copy(); f[:,1]=0
        p=p+DT*(s*f-lam*(p-c))
    return out
for s in [0.2,0.3,0.5]:
    for lam in [0.0,0.03,0.1]:
        report(ate(follow(RG,s,lam)),f'gyroR s{s} lam{lam}',ref)
