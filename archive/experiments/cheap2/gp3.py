from gp2 import *
def phys(D,B,tu=2.0,tv=2.0,K0=200.0,g=9.81):
    W=D['W']/DT; N,K=W.shape[:2]
    bx=cum(W[...,0],0.0,K0); bz=cum(W[...,2],0.0,K0)
    bx=np.concatenate([np.zeros((N,1)),bx[:,:-1]],1); bz=np.concatenate([np.zeros((N,1)),bz[:,:-1]],1)   # causal (previous)
    ux=np.zeros(N); uz=np.zeros(N); vx=np.zeros(N); vz=np.zeros(N); out=np.zeros((N,K,4))
    for k in range(K):
        wy=W[:,k,1]-B[:,k]; wx=W[:,k,0]-bx[:,k]; wz=W[:,k,2]-bz[:,k]
        ux,uz=ux+DT*(wz-wy*uz)-DT/tu*ux, uz+DT*(-wx+wy*ux)-DT/tu*uz
        vx,vz=vx+DT*(g*ux-wy*vz)-DT/tv*vx, vz+DT*(g*uz+wy*vx)-DT/tv*vz
        out[:,k]=np.stack([ux,uz,vx,vz],1)
    return out
_cache={}
def featp(D,B,which,pair=2,ph=None,win=20):
    F=feats(D,B,WIN=win,PAIR=pair); C=ctx(D,B,which)
    parts=[F]+([C] if C is not None else [])
    if ph is not None: parts.append(phys(D,B,**ph))
    return np.concatenate(parts,-1)
def trainp(which,ph,train_sets=('tr','rdag'),Dn=128,ell=8.0,lam=0.1,pair=2,win=20,seed=0):
    Fs=[];Ys=[]
    for D in datasets(train_sets):
        F=featp(D,D['B'],which,pair,ph,win); V=targets(D); Fs.append(F[:,20:].reshape(-1,F.shape[-1])); Ys.append(np.maximum(V[:,20:,2],0).reshape(-1,1))
    X=np.concatenate(Fs); y=np.concatenate(Ys); mu=X.mean(0); sd=X.std(0)+1e-6
    m=RFF(X.shape[1],Dn,ell,lam,seed).fit((X-mu)/sd,y); m.mu=mu; m.sd=sd; return m
def predp(m,D,which,ph,pair=2,win=20):
    F=featp(D,D['B'],which,pair,ph,win); N,K=F.shape[:2]
    return np.maximum(m.pred(((F-m.mu)/m.sd).reshape(N*K,-1)).reshape(N,K),0)
if __name__=='__main__':
    D=s3(); dev=np.array(['dev' in s for s in D['sets']]); Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
    V=targets(Dd); fw=np.maximum(V[...,2],0)
    P=phys(Dd,Dd['B']); print('phys vz corr with fwd', np.corrcoef(P[...,3].ravel(),fw.ravel())[0,1])
    base=follow(Dd,rule(Dd))
    def rep(nm,e,pr):
        d,rd=Wsum(e,Dd['sets'],np.ones(len(e),bool)); c=np.corrcoef(pr.ravel(),fw.ravel())[0,1]
        print(f'{nm:50s} dev W {d:.3f} {np.round(rd,2)} all {e.mean():.3f} win {(e<base).sum()}/{len(e)} corr {c:.3f}',flush=True)
    for which,ph,pair,win in [([],None,2,20),([],dict(),2,20),([],dict(tu=4.0,tv=4.0),2,20),([],None,4,60),([],dict(),4,60),(['cy','hit','thr','tr'],dict(),2,20)]:
        m=trainp(which,ph,pair=pair,win=win); pr=predp(m,Dd,which,ph,pair=pair,win=win)
        for g in [1.0,1.1,1.2]: rep(f'{"+".join(which) or "-"} ph{ph} p{pair} w{win} g{g}',follow(Dd,g*pr),pr)
