import sys, numpy as np
sys.path.insert(0,'/var/tmp/realism-94445/cheap')
from gp import feats, targets, RFF
from sim2 import load, DT, C0, const_ate
from load import qmat
CH='/var/tmp/realism-94445/cheap/'
G={'room':['s3-dev','s3-test'],'wh':['s3-warehouse-dev','s3-warehouse-test'],'fo':['s3-forest-dev','s3-forest-test']}
def s3():
    D=load(CH+'batch.npz'); Z=np.load(CH+'sat12.npz'); D['B']=Z['B1']; return D
def Wsum(e,sets,m):
    r=[e[m&np.isin(sets,v)].mean() for v in G.values()]; return 0.5*r[0]+0.25*r[1]+0.25*r[2], r
def follow(D,sp,lat=None,lam=0.01,sig=0.005,psi_true=None):
    P,W,B=D['P'],D['W'],D['B']; N,K=P.shape[:2]
    Wy=W[:,:,1]-B*DT; psi=np.zeros(N); p=np.zeros((N,3)); se=np.zeros(N); t=np.arange(K)*DT
    for k in range(K):
        se+=((p-P[:,k])**2).sum(1); psi=psi+Wy[:,k] if psi_true is None else psi_true[:,k]
        g=np.exp(-0.5*(sig*t[k])**2); s=sp[:,k]*g
        vx=s*np.sin(psi); vz=s*np.cos(psi)
        if lat is not None: l=lat[:,k]*g; vx=vx+l*np.cos(psi); vz=vz-l*np.sin(psi)
        p[:,0]+=DT*(vx-lam*(p[:,0]-C0[0])); p[:,2]+=DT*(vz-lam*(p[:,2]-C0[2])); p[:,1]+=DT*(-lam*(p[:,1]-C0[1]))
    return np.sqrt(se/K)
def ema(x,tau,init):
    y=np.zeros_like(x); v=np.full(x.shape[0],init,dtype=float); a=DT/tau
    for k in range(x.shape[1]): v=v+a*(x[:,k]-v); y[:,k]=v
    return y
def rule(D,s0=0.8,w0=1.0,tw=0.25):
    e=ema(np.abs(D['W'][:,:,1])/DT,tw,0.6); return s0*np.clip(1-e/w0,0,1)
def report(nm,e,D,base=None):
    sets=D['sets']; dev=np.array(['dev' in s for s in sets])
    d,rd=Wsum(e,sets,dev); t_,rt=Wsum(e,sets,~dev)
    w='' if base is None else ' win %d/%d'%((e<base).sum(),len(e))
    print(f'{nm:38s} dev W {d:.3f} {np.round(rd,2)} | test W {t_:.3f} {np.round(rt,2)} | all {e.mean():.3f}{w}',flush=True)
def sat_bias(Wy, WP=0.639, WN=0.657, delta=0.06, kmin=0.02, clipc=0.03):
    g=Wy/DT; n=Wy.shape[0]
    bp=np.zeros(n); bn=np.zeros(n); cp=np.zeros(n); cn=np.zeros(n); bh=np.zeros(n); out=np.zeros_like(g); H=np.zeros_like(g)
    for k in range(Wy.shape[1]):
        out[:,k]=bh; x=g[:,k]
        mp=np.abs(x-WP-bh)<delta; mn=(~mp)&(np.abs(x+WN-bh)<delta); H[:,k]=mp|mn
        cp+=mp; cn+=mn
        kp=np.maximum(1/np.maximum(cp,1),kmin); kn=np.maximum(1/np.maximum(cn,1),kmin)
        bp=np.where(mp,bp+kp*np.clip(x-WP-bp,-clipc,clipc),bp); bn=np.where(mn,bn+kn*np.clip(x+WN-bn,-clipc,clipc),bn)
        bh=np.where(mp|mn,np.clip((cp*bp+cn*bn)/np.maximum(cp+cn,1),-0.15,0.15),bh)
    return out,H
