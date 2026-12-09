"""Part A study: learned forward-speed predictors from cheap IMU features; twin ATE on val. usage: cheapA.py [frac ...]"""
import numpy as np, sys, json
from cheapfeat import *
from velnet import scene_of
rng=np.random.default_rng(0)
def loadC(split):
    C=dict(np.load(f'{L}/cache/{split}.npz')); f,b,w=features(C); return C,f,b,w
FEATS=['rule','e1','e2','ctxw','ts','ts03','ta','azd','p1','pctx']
def design(f, kind):
    r=f['rule']
    if kind=='rule': return np.stack([r],-1)
    if kind=='M1': return np.stack([r, r*f['ctxw'], r*f['ts']],-1)
    if kind=='M1p': return np.stack([r, r*f['ctxw'], r*f['ts'], r*f['pctx']],-1)
    if kind=='M2': return np.stack([r, r*f['ctxw'], r*f['ts'], r*f['ts03'], r*f['pctx'], f['e2'], np.ones_like(r)],-1)
    if kind=='M3': return np.stack([np.ones_like(r)]+[f[k] for k in FEATS]+[r*f['ctxw'], r*f['ts'], r*f['pctx']],-1)
def fit(X, y, lam=1e-3):
    A=X.reshape(-1,X.shape[-1]); t=y.reshape(-1); return np.linalg.solve(A.T@A+lam*np.eye(A.shape[1])*len(A)/1e4, A.T@t)
def predict(X, wts): return np.maximum(0, X@wts)
def report(C, w, s, label):
    a=ate(C, twin(C, s, w)); k=C['kinds']; out={'all':a.mean()}
    for kk in np.unique(k): out[kk]=a[k==kk].mean()
    print(f'{label:24s} ' + ' '.join(f'{kk} {v:6.3f}' for kk,v in out.items()), flush=True); return a
if __name__=='__main__':
    Ct,ft,bt,wt=loadC('train'); Cv,fv,bv,wv=loadC(sys.argv[1] if len(sys.argv)>1 else 'val')
    scenes=np.array([scene_of(n) for n in Ct['names']]); us=sorted(set(scenes)); rng.shuffle(us)
    print('train flights', len(scenes), 'scenes', len(us), 'val', len(Cv['names']))
    base=report(Cv,wv,0*wv,'const'); report(Cv,wv,0.8*fv['rule'],'rule S0=.8'); report(Cv,wv,np.maximum(Cv['vf'],0),'oracle fwd speed')
    yt=Ct['vf'].astype(np.float64)
    for frac in [0.1,0.3,1.0]:
        keep=np.isin(scenes, us[:max(2,int(round(frac*len(us))))])
        for kind in ['rule','M1','M1p','M2','M3']:
            Xt=design({k:v[keep] for k,v in ft.items()},kind); W=fit(Xt,yt[keep]); s=predict(design(fv,kind),W)
            rm=np.sqrt(((s-Cv['vf'])**2).mean())
            report(Cv,wv,s,f'f{frac} {kind} rmse{rm:.3f}')
