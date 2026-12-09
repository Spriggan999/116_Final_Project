"""Python twin of the IMU-only heading follower (body-frame form): yaw from body-z gyro with yaw-limit-cluster bias,
speed s_k from a callable, motion along the horizontal nose, leash, output in camera-0 axes."""
import numpy as np
from lp import *
DT=0.05
def yaw_rates(fl): return fl['imu'][:,6].reshape(-1,10).mean(1)
def bias_track(r, CP=0.657, CN=-0.639, D=0.06, G=0.02, EG=0.45, TAU=0.25):
    """running yaw bias from the yaw-limit clusters (true body-z rate clusters at +CP / CN)."""
    b=0.0; e=0.0; out=np.zeros_like(r); a=DT/TAU
    for k,x in enumerate(r):
        y=x-b; e+=a*(abs(y)-e)
        if e>EG:
            if abs(y-CP)<D: b+=G*(y-CP)
            elif abs(y-CN)<D: b+=G*(y-CN)
        out[k]=b
    return out
def ema(x, tau):
    a=DT/tau; y=np.zeros_like(x); s=x[0]*0
    for k,v in enumerate(x): s+=a*(v-s); y[k]=s
    return y
def run(fl, speed, bias=None, LAM=0.01, lat=None):
    r=yaw_rates(fl); b=bias_track(r) if bias is None else bias
    w=r-b; psi=np.cumsum(w)*DT; psi=np.concatenate([[0],psi[:-1]])
    s=speed if np.ndim(speed) else np.full(len(r),speed)
    vx=s*np.cos(psi); vy=s*np.sin(psi)
    if lat is not None: vx-=lat*np.sin(psi); vy+=lat*np.cos(psi)
    p=np.zeros((len(r),2)); x=np.zeros(2)
    for k in range(len(r)):
        p[k]=x; x=x+DT*np.array([vx[k],vy[k]]); x-=LAM*DT*x
    P=np.column_stack([p,np.zeros(len(r))])
    Rcb=fl['Tbc'][:3,:3].T
    pc=P@Rcb.T
    return pc
def ate(fl, pc): return float(np.sqrt(((pc-fl['gt'][:,:3])**2).sum(1).mean()))
def rule_speed(fl, b, S0=0.8, W0=1.0, TW=0.25):
    e=ema(np.abs(yaw_rates(fl)-b), TW); return S0*np.maximum(0,1-e/W0)
def true_bias(fl):
    """per-flight constant body-z gyro bias from GT."""
    R=fl['Rwb']; w=logm(np.einsum('nji,njk->nik',R[:-1],R[1:]))*20   # body rates between frames
    g=fl['imu'][:,4:7].reshape(-1,10,3).mean(1)
    return float(np.median(g[1:,2]-w[:,2]))
