from common import *
from load import logm
D=s3(); N,K=D['P'].shape[:2]; W=D['W']; R=qmat(D['Q'])
dR=np.einsum('nkji,nkjl->nkil',R[:,:-1],R[:,1:]); wt=logm(dR)    # rot vec from k to k+1 in cam k frame
for sh in [-1,0,1,2]:
    a=W[:,1+sh:K-1+sh] if sh>=0 else W[:,0:K-2]
    b=wt[:,:a.shape[1]] if sh>=0 else wt[:,1:K-1]
    d=a-b; print('shift',sh,'corr x %.4f y %.4f z %.4f'%tuple(np.corrcoef(a[...,i].ravel(),b[...,i].ravel())[0,1] for i in range(3)),'resid std/frame (rad/s)',np.round(d.std((0,1))/DT,4),'mean bias rms',np.round(np.sqrt((d.mean(1)**2).mean(0))/DT,4))
