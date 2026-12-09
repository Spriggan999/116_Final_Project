import numpy as np, sys
from sim2 import load, DT, C0, const_ate
from load import qmat
def feats(D,B,WIN=20,PAIR=2):
    W=D['W']; A=D['A']; N,K=W.shape[:2]
    r=W/DT; r[...,1]=r[...,1]-B
    th=np.linalg.norm(A,axis=-1)-9.81
    x=np.concatenate([r,th[...,None]],-1)          # (N,K,4)
    xp=np.concatenate([np.repeat(x[:,:1],WIN,1),x],1)
    cols=[]
    for j in range(0,WIN,PAIR):                    # pair means, lag j..j+PAIR-1
        seg=np.stack([xp[:,WIN-j-q:WIN-j-q+K] for q in range(PAIR)],0).mean(0)
        cols.append(seg)
    F=np.concatenate(cols,-1)
    wy=np.abs(r[...,1])
    for tau in [0.25,1.0,3.0]:
        e=np.zeros((N,K)); ee=np.full(N,0.6)
        for k in range(K): ee=ee+(DT/tau)*(wy[:,k]-ee); e[:,k]=ee
        F=np.concatenate([F,e[...,None]],-1)
    return F
def targets(D):
    P=D['P']; R=qmat(D['Q']); V=np.zeros_like(P); V[:,:-1]=(P[:,1:]-P[:,:-1])/DT; V[:,-1]=V[:,-2]
    return np.einsum('nkji,nkj->nki',R,V)
class RFF:
    def __init__(s,dim,D=128,ell=1.0,lam=1e-2,seed=0):
        g=np.random.default_rng(seed); s.Wr=g.normal(size=(dim,D))/ell; s.b=g.uniform(0,2*np.pi,D); s.lam=lam; s.D=D
    def phi(s,X): return np.sqrt(2/s.D)*np.cos(X@s.Wr+s.b)
    def fit(s,X,y):
        Ph=s.phi(X); A=Ph.T@Ph+s.lam*np.eye(s.D); s.w=np.linalg.solve(A,Ph.T@y); s.Ainv=np.linalg.inv(A)
        s.s2=((Ph@s.w-y)**2).mean(0); return s
    def pred(s,X): return s.phi(X)@s.w
    def var(s,X): Ph=s.phi(X); return np.einsum('nd,de,ne->n',Ph,s.Ainv,Ph)*s.lam
