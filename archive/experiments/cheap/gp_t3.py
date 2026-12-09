from gp import *
import sys
Dt=load('batch3.npz'); Zt=np.load('sat3.npz'); Ds=load('batch.npz'); Zs=np.load('sat12.npz'); D2=load('batch2.npz')
Ft=feats(Dt,Zt['B']); Fs=feats(Ds,Zs['B1']); Vt=targets(Dt); Vs=targets(Ds); F2=feats(D2,Zs['B2']); V2=targets(D2)
rdag=np.array([s.startswith('rd-') and s.split('-')[-1] in ('hard','xfast') for s in D2['sets']])
AUG='aug' in sys.argv
if AUG: Ft=np.concatenate([Ft,F2[rdag]]); Vt=np.concatenate([Vt,V2[rdag]])
mu=Ft.reshape(-1,Ft.shape[-1]).mean(0); sd=Ft.reshape(-1,Ft.shape[-1]).std(0)+1e-6
Xt=((Ft-mu)/sd)[:,20:].reshape(-1,Ft.shape[-1]); yt=np.stack([np.maximum(Vt[...,2],0),Vt[...,0]],-1)[:,20:].reshape(-1,2)
Xs=((Fs-mu)/sd); N,K=Xs.shape[:2]
P=Ds['P']; W=Ds['W']; B=Zs['B1']; sets=Ds['sets']
dev=np.array(['dev' in s for s in sets])
G={'room':['s3-dev','s3-test'],'wh':['s3-warehouse-dev','s3-warehouse-test'],'fo':['s3-forest-dev','s3-forest-test']}
def Wsum(e,m): r=[e[m&np.isin(sets,v)].mean() for v in G.values()]; return 0.5*r[0]+0.25*r[1]+0.25*r[2], r
exec(open('gp_t2.py').read().split('def follow')[1].join(['def follow','']) if False else '')
def follow(sp,lam=0.01,sig=0.005):
    Wy=W[:,:,1]-B*DT; psi=np.zeros(N); p=np.zeros((N,3)); se=np.zeros(N); t=np.arange(K)*DT
    for k in range(K):
        se+=((p-P[:,k])**2).sum(1); psi=psi+Wy[:,k]
        s=sp[:,k]*np.exp(-0.5*(sig*t[k])**2)
        p[:,0]+=DT*(s*np.sin(psi)-lam*(p[:,0]-C0[0])); p[:,2]+=DT*(s*np.cos(psi)-lam*(p[:,2]-C0[2])); p[:,1]+=DT*(-lam*(p[:,1]-C0[1]))
    return np.sqrt(se/K)
e=np.zeros((N,K)); ee=np.full(N,0.6)
for k in range(K): ee=ee+0.2*(np.abs(W[:,k,1])/DT-ee); e[:,k]=ee
prior=0.8*np.clip(1-e,0,1); base=follow(prior)
def show(nm,x):
    d,rd=Wsum(x,dev); t_,rt=Wsum(x,~dev); print(f'{nm:34s} dev W {d:.3f} {np.round(rd,2)} | test W {t_:.3f} {np.round(rt,2)} | win {(x<base).sum()}/{N}',flush=True)
show('base prior',base)
m=RFF(Xt.shape[1],128,8.0,0.1).fit(Xt,yt)
pr=np.maximum(m.pred(Xs.reshape(-1,Xs.shape[-1])).reshape(N,K,2)[...,0],0)
np.save('gp_pred_s3%s.npy'%('_aug' if AUG else ''),pr)
for gain in [1.0,1.2,1.4]: show(f'gp gain{gain}',follow(gain*pr))
for gain in [1.0,1.2]: show(f'max(gp*{gain},prior)',follow(np.maximum(gain*pr,prior)))
for a in [0.5]: show(f'blend {a}',follow(a*1.2*pr+(1-a)*prior))
