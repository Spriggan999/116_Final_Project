from common import *
D=s3(); V=targets(D); P=D['P']; N,K=P.shape[:2]
gp=np.load(CH+'gp_pred_s3_aug.npy')
# component errors for gp follower: rerun follow but return per-axis
def follow_xyz(sp,yfun=None,lam=0.01,sig=0.005):
    W,B=D['W'],D['B']; Wy=W[:,:,1]-B*DT; psi=np.zeros(N); p=np.zeros((N,3)); se=np.zeros((N,3)); t=np.arange(K)*DT
    for k in range(K):
        if yfun is not None: p[:,1]=yfun[:,k]
        se+=(p-P[:,k])**2; psi=psi+Wy[:,k]
        g=np.exp(-0.5*(sig*t[k])**2); s=sp[:,k]*g
        p[:,0]+=DT*(s*np.sin(psi)-lam*(p[:,0]-C0[0])); p[:,2]+=DT*(s*np.cos(psi)-lam*(p[:,2]-C0[2])); p[:,1]+=DT*(-lam*(p[:,1]-C0[1]))
    return se/K
se=follow_xyz(1.1*gp); print('gp per-axis mean sq err x y z:',se.mean(0),' ate',np.sqrt(se.sum(1)).mean())
se2=follow_xyz(1.1*gp,yfun=P[:,:,1]); print('gp + true y: ate',np.sqrt(se2.sum(1)).mean())
for s in np.unique(D['sets']):
    m=D['sets']==s; print(s,'y std %.2f  y range %.2f'%(P[m,:,1].std(1).mean(),np.ptp(P[m,:,1],1).mean()),'msq err y %.2f x+z %.2f'%(se[m,1].mean(),(se[m,0]+se[m,2]).mean()))
