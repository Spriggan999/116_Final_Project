from common import *
import itertools
def cum(x,prior,K0=100.0):
    N,K=x.shape; c=np.cumsum(x,1); n=np.arange(1,K+1)
    return (c+prior*K0)/(n+K0)
def ctx(D,B,which):
    W=D['W']/DT; A=D['A']; wy=np.abs(W[...,1]-B); out=[]
    th=np.linalg.norm(A,axis=-1)
    for w in which:
        if w=='cy': out.append(cum(wy,0.45))
        if w=='cy300': out.append(cum(wy,0.45,300.0))
        if w=='e10': out.append(ema(wy,10.0,0.45))
        if w=='e30': out.append(ema(wy,30.0,0.45))
        if w=='hit': _,H=sat_bias(D['W'][:,:,1]); out.append(cum(H,0.45))
        if w=='thr':
            sm=ema(th,0.3,9.81); mu=ema(sm,5.0,9.81); out.append(np.sqrt(cum((sm-mu)**2,0.15**2)))
        if w=='tr':
            wx=W[...,0]-ema(W[...,0],5.0,0); wz=W[...,2]-ema(W[...,2],5.0,0)
            out.append(np.sqrt(cum(ema(wx,0.15,0)**2+ema(wz,0.15,0)**2,0.1**2)))
    return np.stack(out,-1) if out else None
def featx(D,B,which,pair=2):
    F=feats(D,B,PAIR=pair); C=ctx(D,B,which)
    return F if C is None else np.concatenate([F,C],-1)
def datasets(train_sets=('tr','rdag')):
    Ds=[]
    if 'tr' in train_sets: D=load(CH+'batch3.npz'); D['B']=np.load(CH+'sat3.npz')['B']; Ds.append(D)
    if 'rdag' in train_sets or 'rdL' in train_sets:
        D=load(CH+'batch2.npz'); D['B']=np.load(CH+'sat12.npz')['B2']
        lv=['hard','xfast']+(['Lfast','Lhard','Lfaster'] if 'rdL' in train_sets else [])
        m=np.array([s.startswith('rd-') and s.split('-')[-1] in lv for s in D['sets']])
        Ds.append({k:(v[m] if hasattr(v,'shape') and v.shape[:1]==m.shape else v) for k,v in D.items()})
    if 'gen' in train_sets:
        import os
        if os.path.exists('/var/tmp/realism-94445/cheap2/batch5.npz'): D=load('/var/tmp/realism-94445/cheap2/batch5.npz'); D['B']=np.load('/var/tmp/realism-94445/cheap2/batch5.npz')['B']; Ds.append(D)
    if 'adev' in train_sets: D=load('/var/tmp/realism-94445/cheap2/batch4.npz'); D['B']=np.load('/var/tmp/realism-94445/cheap2/batch4.npz')['B']; Ds.append(D)
    return Ds
def train(which,train_sets=('tr','rdag'),Dn=128,ell=8.0,lam=0.1,pair=2,seed=0,target='fwd'):
    Fs=[];Ys=[]
    for D in datasets(train_sets):
        F=featx(D,D['B'],which,pair); V=targets(D); Fs.append(F[:,20:].reshape(-1,F.shape[-1])); Ys.append(np.maximum(V[:,20:,2],0).reshape(-1,1))
    X=np.concatenate(Fs); y=np.concatenate(Ys)
    mu=X.mean(0); sd=X.std(0)+1e-6
    m=RFF(X.shape[1],Dn,ell,lam,seed).fit((X-mu)/sd,y); m.mu=mu; m.sd=sd; return m
def predict(m,D,which,pair=2):
    F=featx(D,D['B'],which,pair); N,K=F.shape[:2]
    return np.maximum(m.pred(((F-m.mu)/m.sd).reshape(N*K,-1)).reshape(N,K),0)
if __name__=='__main__':
    D=s3(); dev=np.array(['dev' in s for s in D['sets']]); Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
    base=follow(Dd,rule(Dd))
    def rep(nm,e):
        d,rd=Wsum(e,Dd['sets'],np.ones(len(e),bool)); print(f'{nm:44s} dev W {d:.3f} {np.round(rd,2)} all {e.mean():.3f} win {(e<base).sum()}/{len(e)}',flush=True)
    rep('rule',base)
    for ts in [('tr','rdag'),('tr','rdag','adev'),('tr','rdL','adev')]:
        for which in [[],['cy'],['cy','hit','thr','tr'],['e10','thr','tr']]:
            m=train(which,ts); pr=predict(m,Dd,which)
            for g in [1.0,1.1,1.2]: rep(f'{"+".join(ts)} {"+".join(which) or "-"} g{g}',follow(Dd,g*pr))
