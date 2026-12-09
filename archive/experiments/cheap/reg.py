from feat import *
from t25 import runx
F=dict(np.load('feat.npz'))
DEVm=np.isin(sets,['s3-dev','s3-warehouse-dev','s3-forest-dev'])
names_=list(F.keys())
def design(keys):
    X=np.stack([F[k] for k in keys]+[np.ones((N,K))],-1)
    return X
ref=ate(const())
Wy=W[:,:,1]-B*DT
for keys in [['e025'],['e025','pitch0.5'],['e025','e1','pitch0.5','pitch1.0','tstraight'],names_]:
    X=design(keys); Xd=X[DEVm][:,20:].reshape(-1,X.shape[-1]); yd=fw[DEVm][:,20:].ravel()
    c=np.linalg.lstsq(Xd,yd,rcond=None)[0]
    pred=np.maximum(X@c,0)
    ct=np.corrcoef(pred[~DEVm][:,20:].ravel(),fw[~DEVm][:,20:].ravel())[0,1]
    print(keys,'coef',c.round(3),'test corr %.3f'%ct)
    for gain in [0.8,1.0]:
        report(ate(runx(Wy,speed=gain*pred*np.exp(-0.5*(0.005*t)**2))),f'  reg gain{gain} lam.01',ref)
