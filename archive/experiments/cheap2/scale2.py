from gp2 import *
def runfeat(D,K0=100.0,p=(-1.0,-1.5,-1.6)):
    W=D['W']/DT; A=D['A']; wy=np.abs(W[...,1]-D['B']); th=np.linalg.norm(A,axis=-1)
    sm=ema(th,0.3,9.81); mu=ema(sm,5.0,9.81)
    wx=W[...,0]-ema(W[...,0],5.0,0); wz=W[...,2]-ema(W[...,2],5.0,0)
    tr=ema(wx,0.15,0)**2+ema(wz,0.15,0)**2
    f0=np.log(cum(wy,np.exp(p[0]),K0)); f1=0.5*np.log(cum((sm-mu)**2,np.exp(2*p[1]),K0)); f2=0.5*np.log(cum(tr,np.exp(2*p[2]),K0))
    return np.stack([f0,f1,f2],-1)
def fitc(Ds,cols,base_fn):
    X=[];y=[]
    for D in Ds:
        F=runfeat(D)[:,-1]; r=base_fn(D); V=targets(D); fw=np.maximum(V[...,2],0)
        X.append(F[:,cols]); y.append(np.log((fw*r).sum(1)/(r*r).sum(1)))
    X=np.concatenate(X); y=np.concatenate(y); A_=np.c_[X,np.ones(len(X))]; return np.linalg.lstsq(A_,y,rcond=None)[0]
def scaled(D,base,c,cols,lo=0.6,hi=1.8):
    F=runfeat(D)[...,cols]; s=np.exp(F@c[:-1]+c[-1]); return base*np.clip(s,lo,hi)
if __name__=='__main__':
    D=s3(); dev=np.array(['dev' in s for s in D['sets']]); Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
    rb=follow(Dd,rule(Dd))
    def rep(nm,e):
        d,rd=Wsum(e,Dd['sets'],np.ones(len(e),bool)); print(f'{nm:50s} dev W {d:.3f} {np.round(rd,2)} all {e.mean():.3f} win {(e<rb).sum()}/{len(e)}',flush=True)
    rep('rule',rb)
    for ts in [('tr','rdag'),('tr','rdL','adev')]:
        Ds=datasets(ts)
        for cols in [[1],[0,1],[0,1,2]]:
            c=fitc(Ds,cols,rule); print(ts,cols,np.round(c,2))
            for g in [1.0,1.1]:
                rep(f'rule*scale {ts} {cols} g{g}',follow(Dd,g*scaled(Dd,rule(Dd),c,cols)))
