from ramp import *
def runq(D,qs,lam=0.01):
    P,W,B=D['P'],D['W'],D['B']; N,K=P.shape[:2]; C=len(qs)
    Wy=W[:,:,1]-B*DT; wa=np.abs(W[:,:,1])/DT; az=-D['A'][...,1]   # thrust ~ imu z = -cam y
    psi=np.zeros(N); p=np.zeros((C,N,3)); se=np.zeros((C,N)); e=np.full(N,0.6)
    sm=np.full(N,9.81); mu=np.full(N,9.81); st={}
    for k in range(K):
        se+=((p-P[None,:,k])**2).sum(-1); psi=psi+Wy[:,k]
        e=e+(DT/0.25)*(wa[:,k]-e); f=np.clip(1-e,0,1)
        sm=sm+(DT/0.3)*(az[:,k]-sm); mu=mu+(DT/5.0)*(sm-mu); dv=sm-mu
        q=np.zeros((C,N))
        for i,(kind,tau,c0) in enumerate(qs):
            key=(kind,tau,c0)
            if kind=='cumvar':
                st[key]=st.get(key,0)+dv*dv; q[i]=np.sqrt(np.sqrt((st[key]+c0*c0*100)/(k+1+100))/c0)
            elif kind=='emaabs':
                a=st.get(key,np.full(N,c0)); a=a+(DT/tau)*(np.abs(dv)-a); st[key]=a; q[i]=np.sqrt(a/c0)
            elif kind=='none': q[i]=1.0
        q=np.clip(q,0.6,1.8)
        s=0.8*f*q
        p[...,0]+=DT*(s*np.sin(psi)-lam*(p[...,0]-C0[0])); p[...,2]+=DT*(s*np.cos(psi)-lam*(p[...,2]-C0[2])); p[...,1]=C0[1]
    return np.sqrt(se/K)
qs=[('none',0,0),('cumvar',0,0.2231)]+[('emaabs',tau,c0) for tau in [10.0,20.0,40.0] for c0 in [0.14,0.17,0.2]]
E=runq(Dd,qs); show(Dd,qs,E,top=12)
