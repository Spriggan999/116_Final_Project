import numpy as np
D=np.load('batch.npz'); P,Q,W,A,sets,fx=D['P'],D['Q'],D['W'],D['A'],D['sets'],D['fx']
N,K=P.shape[:2]; DT=0.05
from load import qmat
RT=qmat(Q)  # (N,K,3,3)
C0=np.array([-0.0485,-0.0105,0.2835])
GROUPS={'room':['s3-dev','s3-test'],'wh':['s3-warehouse-dev','s3-warehouse-test'],'forest':['s3-forest-dev','s3-forest-test']}
def expm(w):
    th=np.linalg.norm(w,axis=-1)[...,None,None]; k=w/np.maximum(np.linalg.norm(w,axis=-1,keepdims=True),1e-12)
    Kx=np.zeros(w.shape[:-1]+(3,3)); Kx[...,0,1]=-k[...,2];Kx[...,0,2]=k[...,1];Kx[...,1,0]=k[...,2];Kx[...,1,2]=-k[...,0];Kx[...,2,0]=-k[...,1];Kx[...,2,1]=k[...,0]
    return np.eye(3)+np.sin(th)*Kx+(1-np.cos(th))*Kx@Kx
def ate(pe): return np.sqrt(((pe-P)**2).sum(-1).mean(1))
def report(e,label='',ref=None,devonly=False):
    s=f'{label:28s}'
    tot=[]
    for g,ss in GROUPS.items():
        for sub in ['dev','test']:
            m=np.isin(sets,[x for x in ss if sub in x]); s+=f' {g[:2]}{sub[0]} {e[m].mean():5.2f}'
        m=np.isin(sets,ss); tot.append(e[m].mean())
    w=0.5*tot[0]+0.25*tot[1]+0.25*tot[2]
    s+=f' | W {w:5.3f}'
    if ref is not None: s+=f' win {int((e<ref).sum())}/{N} maxratio {np.max(e/ref):.2f}'
    print(s); return w
def const(c=C0): return np.broadcast_to(c,P.shape)
