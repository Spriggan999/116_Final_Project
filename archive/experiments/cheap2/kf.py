from common import *
import itertools
D=s3(); P=D['P']; N,K=P.shape[:2]; W=D['W']; A=D['A']; B=D['B']
Vc=targets(D)
def kf(meas, mz_sig=0.3, mx_sig=0.3, qu=1e-4, qv=0.05, qb=1e-4, b0=0.03, u0=0.05, v0=0.5, off=0.0, gain_th=True, clipfwd=False):
    # state [ux, uz, vx, vz, bx, bz]; u = gravity dir (cam), v = cam-frame horizontal velocity, b = gyro bias x,z (rad/s)
    x=np.zeros((N,6)); Pc=np.zeros((N,6,6)); Pc[:,0,0]=Pc[:,1,1]=u0**2; Pc[:,2,2]=Pc[:,3,3]=v0**2; Pc[:,4,4]=Pc[:,5,5]=b0**2
    Q=np.diag([qu**2,qu**2,qv**2,qv**2,qb**2,qb**2])*DT
    out=np.zeros((N,K,2)); I6=np.eye(6)
    for k in range(K):
        w=W[:,k]/DT; wy=w[:,1]-B[:,k]
        g=np.linalg.norm(A[:,k],axis=-1) if gain_th else 9.81
        wx=w[:,0]-x[:,4]; wz=w[:,2]-x[:,5]
        ux,uz,vx,vz=x[:,0],x[:,1],x[:,2],x[:,3]
        # du_x = wz - wy uz ; du_z = -wx + wy ux ; dv_x = g ux - wy vz ; dv_z = g uz + wy vx   (signs checked empirically)
        nux=ux+DT*(wz-wy*uz); nuz=uz+DT*(-wx+wy*ux)
        nvx=vx+DT*(g*ux+off*0 - wy*vz); nvz=vz+DT*(g*uz+off + wy*vx)
        x=np.stack([nux,nuz,nvx,nvz,x[:,4],x[:,5]],1)
        F=np.tile(I6,(N,1,1)); F[:,0,1]=-DT*wy; F[:,0,5]=-DT; F[:,1,0]=DT*wy; F[:,1,4]=DT
        F[:,2,0]=DT*g; F[:,2,3]=-DT*wy; F[:,3,1]=DT*g; F[:,3,2]=DT*wy
        Pc=F@Pc@F.transpose(0,2,1)+Q
        # pseudo measurements: vz = meas, vx = 0
        for idx,z,s in [(3,meas[:,k],mz_sig),(2,np.zeros(N),mx_sig)]:
            S=Pc[:,idx,idx]+s*s; Kg=Pc[:,:,idx]/S[:,None]; r=z-x[:,idx]
            x=x+Kg*r[:,None]; Pc=Pc-Kg[:,:,None]*Pc[:,idx,None,:]
        out[:,k,0]=x[:,2]; out[:,k,1]=x[:,3]
    return out
if __name__=='__main__':
    gp=1.1*np.load(CH+'gp_pred_s3_aug.npy'); r=rule(D)
    base=follow(D,r); gpe=follow(D,gp); report('rule',base,D); report('gp',gpe,D,base)
    for sgn in [1]:
      o=kf(gp)
      print('corr vz',np.corrcoef(o[...,1].ravel(),Vc[...,2].ravel())[0,1],'vx',np.corrcoef(o[...,0].ravel(),Vc[...,0].ravel())[0,1], 'gp corr',np.corrcoef(gp.ravel(),Vc[...,2].ravel())[0,1])
      report('kf gp fwd',follow(D,o[...,1]),D,gpe); report('kf gp fwd+lat',follow(D,o[...,1],lat=o[...,0]),D,gpe)
