from common import *
D=s3(); N,K=D['P'].shape[:2]; W=D['W']; R=qmat(D['Q'])
uT=np.einsum('nkji,j->nki',R,np.array([0,1.,0]))
bt=np.load('btrue_xz.npy')
def rodr(rv):
    th=np.linalg.norm(rv,axis=-1,keepdims=True); k=rv/np.maximum(th,1e-12); th=th[...,None]
    Kx=np.zeros(rv.shape[:-1]+(3,3)); Kx[...,0,1]=-k[...,2]; Kx[...,0,2]=k[...,1]; Kx[...,1,0]=k[...,2]; Kx[...,1,2]=-k[...,0]; Kx[...,2,0]=-k[...,1]; Kx[...,2,1]=k[...,0]
    return np.eye(3)+np.sin(th)*Kx+(1-np.cos(th))*Kx@Kx
for mode in ['exact','small']:
  for t0 in [100,400]:
    u=uT[:,t0].copy(); errs=[]
    for k in range(t0+1,t0+101):
        w=W[:,k].copy(); w[:,0]-=bt[:,k,0]*DT; w[:,2]-=bt[:,k,1]*DT; w[:,1]-=D['B'][:,k]*DT
        if mode=='exact': u=np.einsum('nji,nj->ni',rodr(w),u)
        else: u=np.stack([u[:,0]+(w[:,2]-w[:,1]*u[:,2]),u[:,1],u[:,2]+(-w[:,0]+w[:,1]*u[:,0])],1)
        if k-t0 in (10,20,40,100): errs.append(np.sqrt(((u-uT[:,k])[:,[0,2]]**2).sum(1)).mean())
    print(mode,t0,'tilt err after 0.5,1,2,5 s:',np.round(errs,4))
