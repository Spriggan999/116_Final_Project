from sim import *
ref=ate(const())
V=np.zeros_like(P); V[:,:-1]=(P[:,1:]-P[:,:-1])/DT
sp=np.linalg.norm(V,axis=-1,keepdims=True); U=V/np.maximum(sp,1e-6)
def integ(vel,lam=0.0,c=C0):
    p=np.zeros((N,3)); out=np.zeros_like(P)
    for k in range(K):
        out[:,k]=p; p=p+DT*(vel[:,k]-lam*(p-c))
    return out
for s in [0.4,0.6,0.8]:
    report(ate(integ(s*U)),f'oracle dir, s{s}',ref)
fwd=RT[...,:,2]
report(ate(integ(sp*fwd)),'true speed x nose',ref)
fh=fwd.copy(); fh[...,1]=0
report(ate(integ(sp*fh)),'true speed x horiz nose',ref)
for nz in [0.1,0.3]:
    rng=np.random.default_rng(0); 
    # velocity with a random constant bias of nz m/s
    b=rng.normal(size=(N,1,3))*nz
    report(ate(integ(V+b)),f'true vel + bias {nz}',ref)
    report(ate(integ(V+b,0.05)),f'true vel + bias {nz} lam.05',ref)
