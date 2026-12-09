from gp import *
import itertools
Dt=load('batch3.npz'); Zt=np.load('sat3.npz'); Ds=load('batch.npz'); Zs=np.load('sat12.npz')
Ft=feats(Dt,Zt['B']); Fs=feats(Ds,Zs['B1']); Vt=targets(Dt); Vs=targets(Ds)
mu=Ft.reshape(-1,Ft.shape[-1]).mean(0); sd=Ft.reshape(-1,Ft.shape[-1]).std(0)+1e-6
Xt=((Ft-mu)/sd)[:,20:].reshape(-1,Ft.shape[-1]); yt=np.stack([np.maximum(Vt[...,2],0),Vt[...,0]],-1)[:,20:].reshape(-1,2)
Xs=((Fs-mu)/sd)
dev=np.array(['dev' in s for s in Ds['sets']])
fw=np.maximum(Vs[...,2],0)
np.savez('gpdata.npz',mu=mu,sd=sd)
for D_,ell,lam in itertools.product([128,256],[2.0,4.0,8.0],[1e-2,1e-1]):
    m=RFF(Xt.shape[1],D_,ell,lam).fit(Xt,yt)
    p=m.pred(Xs.reshape(-1,Xs.shape[-1])).reshape(Xs.shape[0],Xs.shape[1],2)
    c=lambda mask: np.corrcoef(p[mask][:,20:,0].ravel(),fw[mask][:,20:].ravel())[0,1]
    ct=np.corrcoef(m.pred(Xt)[:,0],yt[:,0])[0,1]
    print(f'D{D_} ell{ell} lam{lam}: train corr {ct:.3f}  s3 dev corr {c(dev):.3f} test corr {c(~dev):.3f}',flush=True)
