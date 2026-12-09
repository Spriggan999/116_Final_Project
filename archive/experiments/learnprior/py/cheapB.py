"""Part A, trajectory-level fit: the twin is linear in the speed, so the speed-model weights that minimise the mean squared
position error (the ATE objective) solve a least-squares problem. usage: cheapB.py VALSPLIT [models]"""
import numpy as np, sys, json
from cheapfeat import *
from cheapA import design, report
from velnet import scene_of
def basis(C, X, w):   # (F,N,3,M) trajectory of each feature column used alone as the speed
    return np.stack([twin(C, X[...,m], w).astype(np.float32) for m in range(X.shape[-1])],-1)
def fitpos(B, pos, lam=1e-3):
    F,N=B.shape[:2]; A=B.reshape(-1,B.shape[-1]); t=pos.reshape(-1)
    G=A.T@A; return np.linalg.solve(G+lam*np.trace(G)/len(G)*np.eye(len(G)), A.T@t)
if __name__=='__main__':
    val=sys.argv[1] if len(sys.argv)>1 else 'val'; kinds=sys.argv[2].split(',') if len(sys.argv)>2 else ['rule','M1','M1p','M2','M3']
    rng=np.random.default_rng(0)
    Ct=dict(np.load(f'{L}/cache/train.npz')); ft,bt,wt=features(Ct); Cv=dict(np.load(f'{L}/cache/{val}.npz')); fv,bv,wv=features(Cv)
    scenes=np.array([scene_of(n) for n in Ct['names']]); us=sorted(set(scenes)); rng.shuffle(us)
    print('train flights', len(scenes), 'scenes', len(us), 'val', len(Cv['names']), flush=True)
    report(Cv,wv,0*wv,'const'); report(Cv,wv,0.8*fv['rule'],'rule S0=.8')
    out={}
    for kind in kinds:
        Xt=design(ft,kind); Bt=basis(Ct,Xt,wt); Xv=design(fv,kind)
        for frac in [0.1,0.3,1.0]:
            keep=np.isin(scenes, us[:max(2,int(round(frac*len(us))))])
            W=fitpos(Bt[keep], Ct['pos'][keep].astype(np.float64))
            s=np.maximum(0, Xv@W); a=report(Cv,wv,s,f'pos-fit f{frac} {kind}')
            out[f'{kind}_{frac}']=dict(w=W.tolist(), ate=float(a.mean()))
    json.dump(out, open(f'{L}/logs/cheapB_{val}.json','w'))
