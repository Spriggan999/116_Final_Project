from ramp import *
from scale2 import runfeat
def run2(D,params,F1,lam=0.01,sig=0.005):
    P,W,B=D['P'],D['W'],D['B']; N,K=P.shape[:2]; C=len(params)
    g=lambda k,d=None: np.array([p.get(k,d) for p in params],float)[:,None]
    s0,w0,tw,up,a,f0=g('s0'),g('w0'),g('tw',0.25),g('up',99),g('a',0),g('f0',-1.5)
    Wy=W[:,:,1]-B*DT; wa=np.abs(W[:,:,1])/DT
    psi=np.zeros((1,N)); p=np.zeros((C,N,3)); se=np.zeros((C,N)); e=np.full((C,N),0.6); r=np.zeros((C,N))
    for k in range(K):
        se+=((p-P[None,:,k])**2).sum(-1); psi=psi+Wy[None,:,k]
        e=e+(DT/tw)*(wa[None,:,k]-e); f=np.clip(1-e/w0,0,1)
        r=r+np.clip(f-r,-99*DT,up*DT)
        sc=np.clip(np.exp(a*(F1[None,:,k]-f0)),0.6,1.8)
        s=s0*r*sc*np.exp(-0.5*(sig*k*DT)**2)
        p[...,0]+=DT*(s*np.sin(psi)-lam*(p[...,0]-C0[0])); p[...,2]+=DT*(s*np.cos(psi)-lam*(p[...,2]-C0[2])); p[...,1]+=DT*(-lam*(p[...,1]-C0[1]))
    return np.sqrt(se/K)
if __name__=='__main__':
    F1=runfeat(Dd)[...,1]
    print('F1 end mean room/big', F1[:,-1][~np.isin(Dd['sets'],['s3-warehouse-dev','s3-forest-dev'])].mean(), F1[:,-1][np.isin(Dd['sets'],['s3-warehouse-dev','s3-forest-dev'])].mean())
    grid=dict(s0=[0.7,0.8,0.9,1.0],w0=[1.0,1.3],up=[0.3,0.6,99],a=[0,0.25,0.4,0.6])
    params=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]
    E=np.concatenate([run2(Dd,params[i:i+48],F1) for i in range(0,len(params),48)])
    np.save('ramp2_E.npy',E); show(Dd,params,E,top=20)
