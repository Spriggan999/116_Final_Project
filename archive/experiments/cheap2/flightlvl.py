from common import *
def ffeat(D):
    W=D['W']/DT; A=D['A']; N,K=W.shape[:2]
    wx=W[...,0]-W[...,0].mean(1,keepdims=True); wz=W[...,2]-W[...,2].mean(1,keepdims=True)
    hp=lambda x,t: x-ema(x,t,0)
    th=np.linalg.norm(A,axis=-1); thd=hp(th,2.0)
    tx=hp(np.cumsum(wx,1)*DT,1.5); tz=hp(np.cumsum(wz,1)*DT,1.5)
    sm=lambda x,t: ema(x,t,0)
    F=dict(rw=np.sqrt((sm(wx,0.15)**2+sm(wz,0.15)**2).mean(1)), rth=np.sqrt((sm(thd,0.25)**2).mean(1)), rt=np.sqrt((tx**2+tz**2).mean(1)),
           ey=np.abs(W[...,1]).mean(1), rtx=np.sqrt((tx**2).mean(1)), rwx=np.sqrt((sm(wx,0.15)**2).mean(1)))
    return F
out={}
for nm,D in [('s3',s3()),('tr',load(CH+'batch3.npz')),('rd',load(CH+'batch2.npz'))]:
    V=targets(D); fw=np.maximum(V[...,2],0).mean(1); F=ffeat(D)
    keep=np.ones(len(fw),bool) if nm!='rd' else np.array([s.startswith('rd-') and not any(x in s for x in ['Lwindy','Lnoisy','Lextreme','Ldefault']) for s in D['sets']])
    print('==',nm,keep.sum())
    for k,v in F.items(): print('  %s corr with mean fwd %.3f  log-log %.3f'%(k,np.corrcoef(v[keep],fw[keep])[0,1],np.corrcoef(np.log(v[keep]),np.log(fw[keep]))[0,1]))
    v=F['rt']**2/F['rwx']; print('  rt^2/rwx log corr %.3f'%np.corrcoef(np.log(v[keep]),np.log(fw[keep]))[0,1])
    v=F['rtx']; print('  rtx*9.81 vs fw ratio median', np.median(fw[keep]/v[keep]))
    if nm=='s3':
        gp=1.1*np.load(CH+'gp_pred_s3_aug.npy'); rat=np.log(fw/gp.mean(1))
        for k,v in F.items(): print('  %s corr with log(true/gp) %.3f'%(k,np.corrcoef(np.log(v),rat)[0,1]))
