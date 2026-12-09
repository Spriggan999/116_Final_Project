from gp2 import *
def fl(D):
    W=D['W']/DT; A=D['A']; wy=np.abs(W[...,1]-D['B']); th=np.linalg.norm(A,axis=-1)
    sm=ema(th,0.3,9.81); mu=ema(sm,5.0,9.81)
    wx=W[...,0]-ema(W[...,0],5.0,0); wz=W[...,2]-ema(W[...,2],5.0,0)
    tr=ema(wx,0.15,0)**2+ema(wz,0.15,0)**2
    r=rule(D); V=targets(D); fw=np.maximum(V[...,2],0)
    out={}
    for T in [200,400,1200]:
        out[T]=np.stack([np.log(wy[:,:T].mean(1)),0.5*np.log(((sm-mu)[:,20:T]**2).mean(1)),0.5*np.log(tr[:,20:T].mean(1))],1)
    y=np.log((fw*r).sum(1)/(r*r).sum(1))
    return out,y
Ds=datasets(('tr','rdL','adev')); Fs=[fl(D) for D in Ds]
D=s3(); dev=np.array(['dev' in s for s in D['sets']]); Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
Fd,yd=fl(Dd)
big=np.array([('warehouse' in s or 'forest' in s) for s in Dd['sets']])
for T in [200,400,1200]:
    X=np.concatenate([f[0][T] for f in Fs]); y=np.concatenate([f[1] for f in Fs])
    for cols in [[0],[1],[2],[0,1],[0,1,2]]:
        A_=np.c_[X[:,cols],np.ones(len(X))]; c=np.linalg.lstsq(A_,y,rcond=None)[0]
        pd=np.c_[Fd[T][:,cols],np.ones(len(yd))]@c
        print('T',T,'cols',cols,'train corr %.2f'%np.corrcoef(A_@c,y)[0,1],'dev corr %.2f'%np.corrcoef(pd,yd)[0,1],'dev rmse %.3f (const %.3f)'%(np.sqrt(((pd-yd)**2).mean()),yd.std()),'coef',np.round(c,2))
    print('  feature means room/big on dev:',np.round(Fd[T][~big].mean(0),2),np.round(Fd[T][big].mean(0),2),' y room/big %.2f %.2f'%(yd[~big].mean(),yd[big].mean()))
