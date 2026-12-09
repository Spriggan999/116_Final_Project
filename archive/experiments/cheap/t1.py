from sim import *
ref=ate(const()); report(ref,'const_q')
report(ate(const(np.zeros(3))),'origin',ref)
# oracle attitude nose follower
def follow(Rs,s,lam,c=C0,horiz=True):
    p=np.zeros((N,3)); out=np.zeros_like(P)
    for k in range(K):
        out[:,k]=p
        f=Rs[:,k,:,2].copy()
        if horiz: f[:,1]=0
        p=p+DT*(s*f-lam*(p-c))
    return out
for s in [0.3,0.5]:
    for lam in [0.0,0.05,0.1,0.2]:
        report(ate(follow(RT,s,lam)),f'oracleR s{s} lam{lam}',ref)
