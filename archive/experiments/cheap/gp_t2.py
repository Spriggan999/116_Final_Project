from gp import *
Dt=load('batch3.npz'); Zt=np.load('sat3.npz'); Ds=load('batch.npz'); Zs=np.load('sat12.npz')
Ft=feats(Dt,Zt['B']); Fs=feats(Ds,Zs['B1']); Vt=targets(Dt); Vs=targets(Ds)
mu=Ft.reshape(-1,Ft.shape[-1]).mean(0); sd=Ft.reshape(-1,Ft.shape[-1]).std(0)+1e-6
Xt=((Ft-mu)/sd)[:,20:].reshape(-1,Ft.shape[-1]); yt=np.stack([np.maximum(Vt[...,2],0),Vt[...,0]],-1)[:,20:].reshape(-1,2)
Xs=((Fs-mu)/sd); N,K=Xs.shape[:2]
P=Ds['P']; W=Ds['W']; B=Zs['B1']; sets=Ds['sets']
dev=np.array(['dev' in s for s in sets])
G={'room':['s3-dev','s3-test'],'wh':['s3-warehouse-dev','s3-warehouse-test'],'fo':['s3-forest-dev','s3-forest-test']}
def Wsum(e,m): r=[e[m&np.isin(sets,v)].mean() for v in G.values()]; return 0.5*r[0]+0.25*r[1]+0.25*r[2], r
def follow(sp,lat=None,lam=0.01,sig=0.005):
    Wy=W[:,:,1]-B*DT; psi=np.zeros(N); p=np.zeros((N,3)); se=np.zeros(N); t=np.arange(K)*DT
    for k in range(K):
        se+=((p-P[:,k])**2).sum(1); psi=psi+Wy[:,k]
        g=np.exp(-0.5*(sig*t[k])**2); s=sp[:,k]*g
        vx=s*np.sin(psi); vz=s*np.cos(psi)
        if lat is not None: l=lat[:,k]*g; vx+=l*np.cos(psi); vz-=l*np.sin(psi)
        p[:,0]+=DT*(vx-lam*(p[:,0]-C0[0])); p[:,2]+=DT*(vz-lam*(p[:,2]-C0[2])); p[:,1]+=DT*(-lam*(p[:,1]-C0[1]))
    return np.sqrt(se/K)
ref=const_ate(Ds)
# baseline prior
e=np.zeros((N,K)); ee=np.full(N,0.6)
for k in range(K): ee=ee+0.2*(np.abs(W[:,k,1])/DT-ee); e[:,k]=ee
base=follow(0.8*np.clip(1-e,0,1))
def show(nm,x): 
    d,rd=Wsum(x,dev); t_,rt=Wsum(x,~dev); print(f'{nm:40s} dev W {d:.3f} {np.round(rd,2)} | test W {t_:.3f} {np.round(rt,2)} | win vs base {(x<base).sum()}/{N}',flush=True)
show('const',ref); show('base prior',base)
for D_,ell in [(128,8.0),(256,8.0),(256,16.0)]:
    m=RFF(Xt.shape[1],D_,ell,0.1).fit(Xt,yt)
    pr=m.pred(Xs.reshape(-1,Xs.shape[-1])).reshape(N,K,2)
    v=m.var(Xs.reshape(-1,Xs.shape[-1])).reshape(N,K)
    for gain in [0.8,1.0,1.2]:
        show(f'RFF D{D_} ell{ell} fwd gain{gain}',follow(gain*np.maximum(pr[...,0],0)))
    show(f'RFF D{D_} ell{ell} fwd+lat',follow(np.maximum(pr[...,0],0),lat=pr[...,1]))
    vq=np.quantile(v,0.5); show(f'RFF D{D_} ell{ell} var-shrink',follow(np.maximum(pr[...,0],0)/(1+v/vq)*2))
