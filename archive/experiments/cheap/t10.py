from sim import *
Vt=np.zeros_like(P); Vt[:,1:]=(P[:,1:]-P[:,:-1])/DT
Vc=np.einsum('nkji,nkj->nki',RT,Vt)
fs=Vc[...,2]  # forward speed
w=np.linalg.norm(W,axis=-1)/DT
wy=np.abs(W[...,1])/DT
th=np.linalg.norm(A,axis=-1)
def ema(x,tau):
    y=np.zeros_like(x); a=DT/tau
    for k in range(1,K): y[:,k]=y[:,k-1]+a*(x[:,k]-y[:,k-1])
    return y
for tau in []:
    for nm,f in [('|w|',w),('|wy|',wy),('thrust dev',np.abs(th-9.81)),('az',A[...,1])]:
        x=ema(f,tau); y=ema(fs,tau)
        c=np.corrcoef(x[:,100:].ravel(),y[:,100:].ravel())[0,1]
        print(tau,nm,'corr with fwd speed %.2f'%c)
x=ema(wy,0.5)[:,40:].ravel(); y=ema(fs,0.5)[:,40:].ravel()
for lo,hi in [(0,.1),(.1,.2),(.2,.3),(.3,.5),(.5,.8),(.8,1.2),(1.2,5)]:
    m=(x>=lo)&(x<hi); print(f'|wy| {lo}-{hi}: frac {m.mean():.2f} fwd speed mean {y[m].mean():.2f} sd {y[m].std():.2f}')
for g,ss in GROUPS.items():
    mm=np.isin(sets,ss); xx=ema(wy,0.5)[mm][:,40:].ravel(); yy=ema(fs,0.5)[mm][:,40:].ravel()
    print(g,[round(yy[(xx>=lo)&(xx<hi)].mean(),2) for lo,hi in [(0,.1),(.1,.2),(.2,.3),(.3,.5),(.5,.8),(.8,5)]])
