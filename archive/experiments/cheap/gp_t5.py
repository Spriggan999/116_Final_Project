from gp import *
Dt=load('batch3.npz'); Zt=np.load('sat3.npz'); Ds=load('batch.npz'); Zs=np.load('sat12.npz'); D2=load('batch2.npz')
Ft=feats(Dt,Zt["B"],PAIR=4); Vt=targets(Dt); F2=feats(D2,Zs["B2"],PAIR=4); V2=targets(D2); Fs=feats(Ds,Zs["B1"],PAIR=4)
rdag=np.array([s.startswith('rd-') and s.split('-')[-1] in ('hard','xfast') for s in D2['sets']])
Ft=np.concatenate([Ft,F2[rdag]]); Vt=np.concatenate([Vt,V2[rdag]])
mu=Ft.reshape(-1,Ft.shape[-1]).mean(0); sd=Ft.reshape(-1,Ft.shape[-1]).std(0)+1e-6
Xt=((Ft-mu)/sd)[:,20:].reshape(-1,Ft.shape[-1]); yt=np.maximum(Vt[...,2],0)[:,20:].ravel()
def follow(D,B,sp,lam=0.01,sig=0.005):
    P,W=D['P'],D['W']; N,K=P.shape[:2]
    Wy=W[:,:,1]-B*DT; psi=np.zeros(N); p=np.zeros((N,3)); se=np.zeros(N); t=np.arange(K)*DT
    for k in range(K):
        se+=((p-P[:,k])**2).sum(1); psi=psi+Wy[:,k]
        s=sp[:,k]*np.exp(-0.5*(sig*t[k])**2)
        p[:,0]+=DT*(s*np.sin(psi)-lam*(p[:,0]-C0[0])); p[:,2]+=DT*(s*np.cos(psi)-lam*(p[:,2]-C0[2])); p[:,1]+=DT*(-lam*(p[:,1]-C0[1]))
    return np.sqrt(se/K)
sets=Ds['sets']; dev=np.array(['dev' in s for s in sets])
G={'room':['s3-dev','s3-test'],'wh':['s3-warehouse-dev','s3-warehouse-test'],'fo':['s3-forest-dev','s3-forest-test']}
def Wsum(e,m): r=[e[m&np.isin(sets,v)].mean() for v in G.values()]; return 0.5*r[0]+0.25*r[1]+0.25*r[2], r
L=np.array([s.split('-')[-1] for s in D2['sets']]); Lm=np.isin(L,['Ldefault','Lwindy','Lnoisy','Lextreme']); rt=np.array([s.startswith('rt-') for s in D2['sets']])
print('const L-levels %.3f'%const_ate(D2)[Lm].mean())
for Dn in [128]:
    m=RFF(Xt.shape[1],Dn,8.0,0.1).fit(Xt,yt)
    np.savez(f'gp_model_P4_D{Dn}.npz',Wr=m.Wr,b=m.b,w=m.w,mu=mu,sd=sd)
    p1=np.maximum(m.pred(((Fs-mu)/sd).reshape(-1,Fs.shape[-1])).reshape(Fs.shape[:2]),0)
    p2=np.maximum(m.pred(((F2-mu)/sd).reshape(-1,F2.shape[-1])).reshape(F2.shape[:2]),0)
    for gain in [1.0,1.1,1.2]:
        e1=follow(Ds,Zs['B1'],gain*p1); e2=follow(D2,Zs['B2'],gain*p2)
        d,rd=Wsum(e1,dev); t_,rtt=Wsum(e1,~dev)
        print(f'D{Dn} gain{gain}: s3 dev W {d:.3f} {np.round(rd,2)} test W {t_:.3f} {np.round(rtt,2)} | L-levels {e2[Lm].mean():.3f} rt agile+fast {e2[rt&~Lm].mean():.3f}',flush=True)
