from common import *
import itertools, sys
D=s3(); dev=np.array(['dev' in s for s in D['sets']])
Dd={k:(v[dev] if hasattr(v,'shape') and v.shape[:1]==dev.shape else v) for k,v in D.items()}
def run(D,params,lam=0.01,sig=0.005):
    P,W,B=D['P'],D['W'],D['B']; N,K=P.shape[:2]; C=len(params)
    g=lambda k,d=None: np.array([p.get(k,d) for p in params],float)[:,None]
    s0,w0,tw,up,dn,cyk,cy0=g('s0'),g('w0'),g('tw'),g('up',99),g('dn',99),g('cyk',0),g('cy0',0.4)
    Wy=W[:,:,1]-B*DT; wa=np.abs(W[:,:,1])/DT
    psi=np.zeros((1,N)); p=np.zeros((C,N,3)); se=np.zeros((C,N)); e=np.full((C,N),0.6); r=np.zeros((C,N)); cs=np.zeros((1,N))
    for k in range(K):
        se+=((p-P[None,:,k])**2).sum(-1); psi=psi+Wy[None,:,k]
        e=e+(DT/tw)*(wa[None,:,k]-e); f=np.clip(1-e/w0,0,1)
        r=r+np.clip(f-r,-dn*DT,up*DT)
        cs=cs+wa[None,:,k]; cm=(cs+0.45*200)/(k+1+200)
        sc=np.exp(-cyk*(cm-cy0))
        s=s0*r*sc*np.exp(-0.5*(sig*k*DT)**2)
        p[...,0]+=DT*(s*np.sin(psi)-lam*(p[...,0]-C0[0])); p[...,2]+=DT*(s*np.cos(psi)-lam*(p[...,2]-C0[2])); p[...,1]+=DT*(-lam*(p[...,1]-C0[1]))
    return np.sqrt(se/K)
def show(D,params,E,top=12):
    sets=D['sets']; res=[]
    for i,pp in enumerate(params):
        d,rd=Wsum(E[i],sets,np.ones(len(sets),bool)); res.append((d,pp,rd,E[i].mean()))
    res.sort(key=lambda r:r[0])
    for d,pp,rd,a in res[:top]: print('%.3f'%d,np.round(rd,2),'all %.3f'%a,pp,flush=True)
if __name__=='__main__':
    grid=dict(s0=[0.8,1.0,1.2],w0=[0.8,1.0,1.3],tw=[0.25,0.5],up=[0.3,0.5,1.0,99],dn=[1.0,3.0,99])
    params=[dict(zip(grid,v)) for v in itertools.product(*grid.values())]
    E=np.concatenate([run(Dd,params[i:i+64]) for i in range(0,len(params),64)])
    np.save('ramp_E.npy',E); show(Dd,params,E)
    print('ref rule:'); show(Dd,[dict(s0=0.8,w0=1.0,tw=0.25)],run(Dd,[dict(s0=0.8,w0=1.0,tw=0.25)]))
