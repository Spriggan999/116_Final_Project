from common import *
D=s3(); V=targets(D); N,K=V.shape[:2]; wy=D['W'][...,1]/DT-D['B']
gp=1.1*np.load(CH+'gp_pred_s3_aug.npy'); fw=np.maximum(V[...,2],0); vl=V[...,0]
for tau in [0.05,0.25,0.5,1.0]:
    e=ema(wy,tau,0)
    for lagged in [0]:
        x=fw*e; c=np.corrcoef(x.ravel(),vl.ravel())[0,1]; k=(x*vl).sum()/(x*x).sum()
        x2=gp*e; c2=np.corrcoef(x2.ravel(),vl.ravel())[0,1]; k2=(x2*vl).sum()/(x2*x2).sum()
        print('tau',tau,'corr(fw*wy,lat) %.3f k %.3f | gp*wy corr %.3f k %.3f'%(c,k,c2,k2), 'corr(wy,lat) %.3f'%np.corrcoef(e.ravel(),vl.ravel())[0,1])
base=follow(D,gp); report('gp',base,D)
for tau in [0.25,1.0]:
    e=ema(wy,tau,0)
    for k in [-0.5,-0.25,0.25,0.5]:
        report(f'gp + lat k{k} tau{tau}',follow(D,gp,lat=k*gp*e),D,base)
