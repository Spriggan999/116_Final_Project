from gp2 import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=s3(); sel=np.where(np.isin(D['sets'],['s3-warehouse-dev','s3-forest-dev','s3-dev']))[0][[0,3,24,26,32,34]]
Dd={k:(v[sel] if hasattr(v,'shape') and v.shape[:1]==(len(D['sets']),) else v) for k,v in D.items()}
m=train(['cy','thr'],('tr','rdag'),ell=12.0); pr=1.1*predict(m,Dd,['cy','thr'])
P=Dd['P']; N,K=P.shape[:2]; Wy=Dd['W'][:,:,1]-Dd['B']*DT; psi=np.zeros(N); p=np.zeros((N,3)); tr=np.zeros((N,K,3))
for k in range(K):
    psi=psi+Wy[:,k]; s=pr[:,k]*np.exp(-0.5*(0.005*k*DT)**2)
    p[:,0]+=DT*(s*np.sin(psi)-0.01*(p[:,0]-C0[0])); p[:,2]+=DT*(s*np.cos(psi)-0.01*(p[:,2]-C0[2])); tr[:,k]=p
fig,ax=plt.subplots(2,3,figsize=(15,10))
for i,a in enumerate(ax.ravel()):
    a.plot(P[i,:,0],P[i,:,2],'k',label='gt'); a.plot(tr[i,:,0],tr[i,:,2],'b',label='gpc'); a.plot(P[i,0,0],P[i,0,2],'ko'); a.axis('equal'); a.grid()
    e=np.sqrt(((tr[i]-P[i])**2).sum(-1).mean()); a.set_title(f"{Dd['names'][i]} ate {e:.2f} yrange {np.ptp(P[i,:,1]):.1f}")
plt.tight_layout(); plt.savefig('viz2.png',dpi=55)
