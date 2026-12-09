from vis import *
b=np.load('bias_true.npy'); E=np.load('E_r1.npy')
al=[];be=[]
for i in range(N):
    x=W[i,1:,1]; y=E[i,1:,1]
    A_=np.stack([x,np.ones_like(x)],1); c=np.linalg.lstsq(A_,y,rcond=None)[0]; al.append(c[0]); be.append(-c[1]/DT)
al=np.array(al); be=np.array(be)
print('slope mean %.3f sd %.3f'%(al.mean(),al.std()))
print('intercept est rms err %.4f corr %.2f'%(np.sqrt(((be-b[:,1])**2).mean()),np.corrcoef(be,b[:,1])[0,1]))
# also slope vs wx, wz cross terms
for j in range(3):
    print('corr dw_y with W_',j, np.mean([np.corrcoef(W[i,1:,j],E[i,1:,1])[0,1] for i in range(N)]).round(3))
# dw_y residual vs true lateral velocity
Vt=np.zeros_like(P); Vt[:,1:]=(P[:,1:]-P[:,:-1])/DT
Vc=np.einsum('nkji,nkj->nki',RT,Vt)
print('corr dw_y with true vcx', np.mean([np.corrcoef(Vc[i,1:,0],E[i,1:,1])[0,1] for i in range(N)]).round(3))
print('mean vcx per flight rms', np.sqrt((Vc[:,:,0].mean(1)**2).mean()).round(3))
