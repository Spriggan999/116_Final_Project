"""Part A: cheap group-level IMU features -> forward speed; evaluate with the cheap twin (unaligned ATE)."""
import numpy as np, sys
from lp import L
DT=0.05
def ema(x,tau,x0=None):
    a=DT/tau; y=np.empty_like(x); s=x[...,0]*0 if x0 is None else x0
    for k in range(x.shape[-1]): s=s+a*(x[...,k]-s); y[...,k]=s
    return y
def bias_track(r, CP=0.657, CN=-0.639, D=0.06, G=0.02, EG=0.45, TAU=0.25):
    """vectorised over flights: r (F,N) body-z rate per frame."""
    F,N=r.shape; b=np.zeros(F); e=np.zeros(F); out=np.zeros_like(r); a=DT/TAU
    for k in range(N):
        y=r[:,k]-b; e+=a*(np.abs(y)-e); on=e>EG
        dp=y-CP; dn=y-CN
        b+=np.where(on&(np.abs(dp)<D),G*dp,0)+np.where(on&(np.abs(dn)<D)&(np.abs(dp)>=D),G*dn,0)
        out[:,k]=b
    return out
def features(C):
    r=C['bm'][:,:,5].astype(np.float64); b=bias_track(r); w=r-b; aw=np.abs(w)
    az=C['bm'][:,:,2].astype(np.float64)
    f={}
    f['e25']=ema(aw,0.25); f['rule']=np.maximum(0,1-f['e25']/1.0)
    f['e1']=ema(aw,1.0); f['e2']=ema(aw,2.0); f['ctxw']=ema(aw,20.0,x0=np.full(len(r),0.4))
    lp2=ema(az,2.0,x0=np.full(len(r),9.81)); lp20=ema(az,20.0,x0=np.full(len(r),9.81)); lp03=ema(az,0.3,x0=np.full(len(r),9.81)); lp5=ema(az,5.0,x0=np.full(len(r),9.81))
    f['ts']=np.sqrt(ema(np.abs(lp2-lp20),20.0,x0=np.full(len(r),0.1))); f['ts03']=np.sqrt(ema(np.abs(lp03-lp5),5.0,x0=np.full(len(r),0.2)))
    f['ta']=ema(np.abs(az-lp2),0.5)
    f['p1']=ema(np.abs(C['bm'][:,:,4].astype(np.float64)),1.0); f['pctx']=ema(np.abs(C['bm'][:,:,4].astype(np.float64)),20.0,x0=np.full(len(r),0.3))
    f['azd']=lp03-lp20
    return f, b, w
def twin(C, s, w, LAM=0.01, start=0):
    """positions in c0 axes from speed s (F,N) and corrected yaw rate w (F,N)."""
    psi=np.concatenate([np.zeros((len(w),1)),np.cumsum(w,1)[:,:-1]*DT],1)
    vx=s*np.cos(psi); vy=s*np.sin(psi); F,N=s.shape; p=np.zeros((F,N,3)); x=np.zeros((F,2))
    for k in range(N):
        p[:,k,:2]=x; x=x+DT*np.stack([vx[:,k],vy[:,k]],1); x-=LAM*DT*x
    return np.einsum('fij,fnj->fni',C['Rcb'].astype(np.float64),p)
def ate(C,pc): return np.sqrt(((pc-C['pos'])**2).sum(-1).mean(1))
