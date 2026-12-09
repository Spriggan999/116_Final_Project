from ramp import *
def runL(D,params):
    P,W,B=D['P'],D['W'],D['B']; N,K=P.shape[:2]; C=len(params)
    g=lambda k,d=None: np.array([p.get(k,d) for p in params],float)[:,None]
    s0,w0,lam,tsc,ts,tw=g('s0',0.8),g('w0',1.0),g('lam',0.01),g('tsc',0.14),g('ts',1),g('tw',0.25)
    Wy=W[:,:,1]-B*DT; wa=np.abs(W[:,:,1])/DT; az=-D['A'][...,1]
    psi=np.zeros(N); p=np.zeros((C,N,3)); p[...,1]=C0[1]; se=np.zeros((C,N)); e=np.full((C,N),0.6)
    sm=np.full(N,9.81); mu=np.full(N,9.81); a=np.tile(tsc,(1,N))
    for k in range(K):
        se+=((p-P[None,:,k])**2).sum(-1); psi=psi+Wy[:,k]
        e=e+(DT/tw)*(wa[None,:,k]-e); f=np.clip(1-e/w0,0,1)
        sm=sm+(DT/0.3)*(az[:,k]-sm); mu=mu+(DT/5.0)*(sm-mu); a=a+(DT/20.0)*(np.abs(sm-mu)[None]-a)
        q=np.where(ts>0,np.clip(np.sqrt(a/tsc),0.6,1.8),1.0)
        s=s0*f*q
        p[...,0]=p[...,0]*(1-DT*lam)+DT*s*np.sin(psi)+DT*lam*C0[0]; p[...,2]=p[...,2]*(1-DT*lam)+DT*s*np.cos(psi)+DT*lam*C0[2]
    return np.sqrt(se/K)
if __name__=='__main__':
    grid=dict(s0=[0.7,0.8,0.9],w0=[0.9,1.0,1.2],lam=[0.005,0.01,0.015],tsc=[0.12,0.14,0.17],tw=[0.25,0.4])
    params=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]
    E=np.concatenate([runL(Dd,params[i:i+54]) for i in range(0,len(params),54)])
    np.save('tune_lean_E.npy',E); show(Dd,params,E,top=15)
    print('default:'); show(Dd,[dict()],runL(Dd,[dict()]))
