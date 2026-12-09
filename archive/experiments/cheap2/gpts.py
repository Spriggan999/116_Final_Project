from gp2 import *
from scale2 import runfeat
D=s3(); dev=np.array(['dev' in s for s in D['sets']]); Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
m=train(['cy','thr'],('tr','rdag'),ell=12.0); pr=predict(m,Dd,['cy','thr'])
F1=runfeat(Dd)[...,1]; base=follow(Dd,1.1*pr)
def rep(nm,e):
    d,rd=Wsum(e,Dd['sets'],np.ones(len(e),bool)); print(f'{nm:40s} dev W {d:.3f} {np.round(rd,2)} all {e.mean():.3f} win {(e<base).sum()}/{len(e)}',flush=True)
rep('gpc 1.1',base)
for a in [0.15,0.3]:
    for g in [1.0,1.1]: rep(f'gpc*ts^{a} g{g}',follow(Dd,g*pr*np.clip(np.exp(a*(F1+1.5)),0.6,1.8)))
for lam,sig in [(0.005,0.005),(0.02,0.005),(0.01,0.0),(0.01,0.01)]: rep(f'gpc lam{lam} sig{sig}',follow(Dd,1.1*pr,lam=lam,sig=sig))
