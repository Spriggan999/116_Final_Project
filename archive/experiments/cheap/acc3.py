from acc2 import *
def accel_thrust(Rs):
    # thrust-only: specific force along camera -y (body z) with magnitude -A_y
    fz=np.zeros_like(A); fz[...,1]=A[...,1]
    return np.einsum('nkij,nkj->nki',Rs,fz)+gvec
ref=ate(const())
awT=accel_thrust(RT)
c=np.corrcoef(awT[:,10:-2,[0,2]].ravel(),At[:,10:-2,[0,2]].ravel())[0,1]; print('oracle thrust-only accel corr',c.round(3), 'resid rms', np.sqrt(((awT-At)[:,10:-2,[0,2]]**2).mean()).round(3))
for taup in [0.5,1.0,2.0,4.0]:
    report(ate(runv(RT,awT,taup=taup)),f'oracle att thrust taup{taup}',ref)
    report(ate(runv(RT,awT,taup=taup,use_vec=False)),f'oracle att thrust taup{taup} noseproj',ref)
# true velocity check
