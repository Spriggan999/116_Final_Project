import numpy as np, itertools
DT=0.05; C0=np.array([-0.0485,-0.0105,0.2835])
def load(fn):
    D=np.load(fn); return dict(P=D['P'],Q=D['Q'],W=D['W'],A=D['A'],sets=D['sets'],names=D['names'])
def sat(Wy, WP=0.639, WN=0.657, delta=0.06, kmin=0.02, clipc=0.03):
    g=Wy/DT; n,K=Wy.shape
    bp=np.zeros(n); bn=np.zeros(n); cp=np.zeros(n); cn=np.zeros(n); bh=np.zeros(n); B=np.zeros_like(g); H=np.zeros_like(g)
    for k in range(K):
        B[:,k]=bh
        x=g[:,k]; mp=np.abs(x-WP-bh)<delta; mn=(~mp)&(np.abs(x+WN-bh)<delta)
        H[:,k]=mp|mn
        cp+=mp; cn+=mn
        kp=np.maximum(1/np.maximum(cp,1),kmin); kn=np.maximum(1/np.maximum(cn,1),kmin)
        bp=np.where(mp,bp+kp*np.clip(x-WP-bp,-clipc,clipc),bp); bn=np.where(mn,bn+kn*np.clip(x+WN-bn,-clipc,clipc),bn)
        bh=np.where(mp|mn,np.clip((cp*bp+cn*bn)/np.maximum(cp+cn,1),-0.15,0.15),bh)
    return B,H
def run1(D,params,Bc):
    P,W=D['P'],D['W']; N,K=P.shape[:2]; B,H=Bc
    C=len(params); g=lambda k,dflt=None: np.array([p.get(k,dflt) for p in params],dtype=float)[:,None]
    s0,w0,tw,sig,lam=g('s0'),g('w0'),g('tw'),g('sig'),g('lam')
    h0,h1,hp,K0=g('h0',-1),g('h1',0),g('hp',0.3),g('K0',200)
    a0,a1,v0,KA,tmu=g('a0',-1),g('a1',0),g('v0',0.25),g('KA',200),g('tmu',5.0)
    th=np.linalg.norm(D['A'],axis=-1); sm=np.full((1,N),9.81); mu=np.full((C,N),9.81); vs=np.zeros((C,N))
    Wy=W[:,:,1]-B*DT; Wg=W[:,:,1]
    psi=np.zeros((C,N)); px=np.zeros((C,N)); pz=np.zeros((C,N)); py=np.zeros((C,N)); e=np.full((C,N),0.6); a=DT/tw
    se=np.zeros((C,N)); hits=np.zeros((1,N))
    for k in range(K):
        se+=(px-P[None,:,k,0])**2+(py-P[None,:,k,1])**2+(pz-P[None,:,k,2])**2
        psi=psi+Wy[None,:,k]
        e=e+a*(np.abs(Wg[None,:,k])/DT-e)
        hits=hits+H[None,:,k]
        Hk=(hits+hp*K0)/(k+1+K0)
        m=np.clip((Hk-h0)/np.maximum(h1-h0,1e-9),0,1)
        sm=sm+(DT/0.3)*(th[None,:,k]-sm); mu=mu+(DT/tmu)*(sm-mu); vs=vs+(sm-mu)**2
        sd=np.sqrt((vs+v0**2*KA)/(k+1+KA))
        m=m*np.clip((sd-a0)/np.maximum(a1-a0,1e-9),0,1)
        s=s0*np.clip(1-e/w0,0,1)*np.exp(-0.5*(sig*k*DT)**2)*m
        px=px+DT*(s*np.sin(psi)-lam*(px-C0[0])); pz=pz+DT*(s*np.cos(psi)-lam*(pz-C0[2])); py=py+DT*(-lam*(py-C0[1]))
    return np.sqrt(se/K)
def run(D,params,Bc): return np.concatenate([run1(D,params[i:i+128],Bc) for i in range(0,len(params),128)])
def const_ate(D): return np.sqrt(((D['P']-C0)**2).sum(-1).mean(1))
