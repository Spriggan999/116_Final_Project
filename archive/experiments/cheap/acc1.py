from tune2 import *
B=np.load('Bsat.npy')
gvec=np.array([0,9.81,0])
def attitude(kc=0.1, ybias=True):
    # gyro integration (camera axes) with y-bias correction and Mahony-like tilt pull toward thrust axis
    R=np.broadcast_to(np.eye(3),(N,3,3)).copy(); out=np.zeros((N,K,3,3))
    for k in range(K):
        w=W[:,k].copy()
        if ybias: w[:,1]-=B[:,k]*DT
        if kc!=0:
            # measured 'up' in camera frame: -A/|A| ; estimated up: R^T (0,-1,0)
            um=A[:,k]/np.linalg.norm(A[:,k],axis=1,keepdims=True)
            ue=-R[:,1,:]  # R^T e_y = row 1 of R -> R^T (0,-1,0) = -R[1,:]
            corr=np.cross(ue,um)  # rotate estimate toward measurement (camera frame)
            w=w-kc*DT*corr   # sign checked empirically below
        R=R@expm(w)
        out[:,k]=R
    return out
def tilt_err(Rs):
    ge=Rs[...,1,:]; gt=RT[...,1,:]
    return np.degrees(np.arccos(np.clip((ge*gt).sum(-1),-1,1)))
if __name__=='__main__':
    for kc in [0,0.05,0.1,0.3,1.0]:
        Rs=attitude(kc); te=tilt_err(Rs)
        print('kc',kc,'tilt err deg median at 10,30,60 s', np.median(te[:,200]).round(2),np.median(te[:,600]).round(2),np.median(te[:,-1]).round(2),'mean all',te.mean().round(2))
