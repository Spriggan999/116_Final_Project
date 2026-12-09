from acc1 import *
import sys
def accel_h(Rs):
    # world (c0) acceleration from specific force, using attitude at frame k (approx)
    aw=np.einsum('nkij,nkj->nki',Rs,A)+gvec
    return aw
Vt=np.zeros_like(P); Vt[:,1:]=(P[:,1:]-P[:,:-1])/DT
At=np.zeros_like(P); At[:,1:-1]=(P[:,2:]-2*P[:,1:-1]+P[:,:-2])/DT**2
def runv(Rs,aw,s0=0.8,w0=1.0,tw=0.25,sig=0.005,lam=0.01,taup=1.0,ka=1.0,use_vec=True):
    psi=np.zeros(N); p=np.zeros((N,3)); out=np.zeros_like(P); e=np.full(N,0.6); a=DT/tw; v=np.zeros((N,3))
    Wy=W[:,:,1]-B*DT
    for k in range(K):
        out[:,k]=p; psi=psi+Wy[:,k]
        e=e+a*(np.abs(W[:,k,1])/DT-e)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*t[k])**2)
        f=np.stack([np.sin(psi),0*psi,np.cos(psi)],1)
        ah=aw[:,k].copy(); ah[:,1]=0
        v=v+DT*ka*ah+(DT/taup)*(s[:,None]*f-v)
        if use_vec: vel=v
        else: vel=np.maximum((v*f).sum(1),0)[:,None]*f
        p=p+DT*(vel-lam*(p-C0))
    return out
if __name__=='__main__':
    ref=ate(const())
    for kc in [0.3,1.0]:
        Rs=attitude(kc); aw=accel_h(Rs)
        # accel quality: corr of horizontal components with truth (2 frames delayed?)
        for lag in [0]:
            c=np.corrcoef(aw[:,10:-2,[0,2]].ravel(),At[:,10:-2,[0,2]].ravel())[0,1]; print('kc',kc,'corr acc',c.round(3))
        for taup in [0.5,1.0,2.0]:
            for ka in [0.5,1.0]:
                report(ate(runv(Rs,aw,taup=taup,ka=ka)),f'kc{kc} taup{taup} ka{ka}',ref)
        report(ate(runv(Rs,aw,taup=1.0,ka=1.0,use_vec=False)),f'kc{kc} taup1 nose-proj',ref)
    report(ate(runv(RT,accel_h(RT),taup=1.0)),'oracle att taup1',ref)
    report(ate(runv(RT,accel_h(RT),taup=3.0)),'oracle att taup3',ref)
