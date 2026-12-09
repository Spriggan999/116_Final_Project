from common import *
import itertools
D=s3(); P=D['P']; N,K=P.shape[:2]; A=D['A']
au=-A[...,1]-9.81      # up specific-force excess (cam y down), per frame
an=np.linalg.norm(A,axis=-1)-9.81
Vt=np.zeros_like(P); Vt[:,:-1]=(P[:,1:]-P[:,:-1])/DT
acc_true=np.zeros((N,K)); acc_true[:,1:-1]=-(Vt[:,1:-1,1]-Vt[:,:-2,1])/DT
print('corr au vs true up acc', np.corrcoef(au[:,5:-5].ravel(),acc_true[:,5:-5].ravel())[0,1], ' an:',np.corrcoef(an[:,5:-5].ravel(),acc_true[:,5:-5].ravel())[0,1])
print('mean au per set',{s:round(float(au[D['sets']==s].mean()),3) for s in np.unique(D['sets'])}, 'mean an',an.mean())
def vy(a,tb,tv,lam,b0=0.0):
    b=np.full(N,b0); v=np.zeros(N); y=np.full(N,C0[1]); se=np.zeros(N)
    for k in range(K):
        se+=(y-P[:,k,1])**2
        b+=(DT/tb)*(a[:,k]-b) if tb>0 else 0
        v=v*(1-DT/tv)+DT*(a[:,k]-b)
        y=y+DT*(-v-lam*(y-C0[1]))
    return se/K
sets=D['sets']; dev=np.array(['dev' in s for s in sets])
def score(se): 
    r=[se[dev&np.isin(sets,v)].mean() for v in G.values()]; rt=[se[~dev&np.isin(sets,v)].mean() for v in G.values()]
    return np.round(r,2),np.round(rt,2)
print('const y msq', score(((P[:,:,1]-C0[1])**2).mean(1)))
for sig,a in [('au',au),('an',an)]:
  res=[]
  for tb,tv,lam in itertools.product([5,10,20,40],[1,2,4,8,1e9],[0,0.02,0.05,0.1]):
    d,t=score(vy(a,tb,tv,lam)); res.append((d.sum(),tb,tv,lam,d,t))
  res.sort(key=lambda r:r[0])
  for r in res[:6]: print(sig,r)
