from common import *
D=s3(); P=D['P']; N,K=P.shape[:2]; W=D['W']; A=D['A']; B=D['B']; R=qmat(D['Q'])
Vc=targets(D)
uT=np.einsum('nkji,j->nki',R,np.array([0,1.,0]))
gp=1.1*np.load(CH+'gp_pred_s3_aug.npy'); r=rule(D)
def vint(meas,ms=0.3,lxs=0.3,qv=0.1):
    # velocity-only KF with true tilt
    v=np.zeros((N,2)); Pv=np.tile(np.eye(2)*0.25,(N,1,1)); out=np.zeros((N,K,2))
    for k in range(K):
        wy=W[:,k,1]/DT-B[:,k]; a=9.81*uT[:,k][:,[0,2]]
        F=np.zeros((N,2,2)); F[:,0,0]=F[:,1,1]=1; F[:,0,1]=-DT*wy; F[:,1,0]=DT*wy
        v=np.einsum('nij,nj->ni',F,v)+DT*a; Pv=F@Pv@F.transpose(0,2,1)+np.eye(2)*qv*qv*DT
        for idx,z,s in [(1,meas[:,k],ms),(0,0*meas[:,k],lxs)]:
            S=Pv[:,idx,idx]+s*s; Kg=Pv[:,:,idx]/S[:,None]; rr=z-v[:,idx]; v=v+Kg*rr[:,None]; Pv=Pv-Kg[:,:,None]*Pv[:,idx,None,:]
        out[:,k]=v
    return out
base=follow(D,gp); report('gp',base,D)
for ms in [0.3,1.0]:
  for qv in [0.05,0.2]:
    o=vint(gp,ms=ms,qv=qv); print('corr',np.corrcoef(o[...,1].ravel(),Vc[...,2].ravel())[0,1])
    report(f'TRUE tilt ms{ms} qv{qv} fwd',follow(D,o[...,1]),D,base); report(f'  +lat',follow(D,o[...,1],lat=o[...,0]),D,base)
