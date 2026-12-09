from common import *
D=s3(); P=D['P']; N,K=P.shape[:2]; R=qmat(D['Q'])
fwd=R[...,:,2]; elev=np.arcsin(np.clip(-fwd[...,1],-1,1))      # nose up >0
right=R[...,:,0]; bank=np.arcsin(np.clip(-right[...,1],-1,1))
h=fwd.copy(); h[...,1]=0; h/=np.linalg.norm(h,axis=-1,keepdims=True)
Vw=np.zeros_like(P); Vw[:,1:-1]=(P[:,2:]-P[:,:-2])/(2*DT)
vf=(Vw*h).sum(-1)
af=np.zeros_like(vf); af[:,1:-1]=(vf[:,2:]-vf[:,:-2])/(2*DT)
m=slice(5,-5)
print('corr af vs elev',np.corrcoef(af[:,m].ravel(),elev[:,m].ravel())[0,1],'fit slope',np.polyfit(elev[:,m].ravel(),af[:,m].ravel(),1))
print('elev std',elev.std(),'bank std',bank.std(), 'elev mean', elev.mean())
# gyro pitch: integrate W[...,0]
th=np.cumsum(D['W'][...,0],1)
print('corr gyro-int pitch (no bias) vs elev, first 5s', np.corrcoef(th[:,:100].ravel(),elev[:,:100].ravel())[0,1])
print('true elev sample', np.round(elev[0,:200:20],3), np.round(th[0,:200:20],3))
np.savez('tilt.npz',elev=elev,bank=bank,vf=vf,af=af)
