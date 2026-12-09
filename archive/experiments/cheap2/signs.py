from common import *
D=s3(); P=D['P']; N,K=P.shape[:2]; W=D['W']; A=D['A']; R=qmat(D['Q'])
u=np.einsum('nkji,j->nki',R,np.array([0,1.,0]))   # gravity dir in cam k
Vw=np.zeros_like(P); Vw[:,1:-1]=(P[:,2:]-P[:,:-2])/(2*DT)
v=np.einsum('nkji,nkj->nki',R,Vw)
w=W/DT  # rates over (k-1,k]
d=lambda x:(x[:,2:]-x[:,:-2])/(2*DT)
wc=0.5*(w[:,1:-1]+w[:,2:])
m=lambda a,b: (np.corrcoef(a.ravel(),b.ravel())[0,1], np.polyfit(b.ravel(),a.ravel(),1)[0])
U=u[:,1:-1]; Vv=v[:,1:-1]
print('dux vs wz', m(d(u[...,0]),wc[...,2]), ' dux vs -wy uz resid', m(d(u[...,0])-wc[...,2], -wc[...,1]*U[...,2]))
print('duz vs -wx', m(d(u[...,2]),-wc[...,0]), ' duz resid vs wy ux', m(d(u[...,2])+wc[...,0], wc[...,1]*U[...,0]))
a=np.einsum('nkji,nkj->nki',R[:,1:-1],d(Vw))  # world accel in cam frame
print('ax vs g ux', m(a[...,0],9.81*U[...,0]), ' az vs g uz', m(a[...,2],9.81*U[...,2]))
print('dvx vs ax', m(d(v[...,0]),a[...,0]), ' dvx-ax vs -wy vz', m(d(v[...,0])-a[...,0], -wc[...,1]*Vv[...,2]))
print('dvz-az vs wy vx', m(d(v[...,2])-a[...,2], wc[...,1]*Vv[...,0]))
print('mean ux %.4f uz %.4f'%(u[...,0].mean(),u[...,2].mean()), 'mean ax %.3f az %.3f'%(a[...,0].mean(),a[...,2].mean()))
r=a[...,2]-9.81*U[...,2]; print('az - g uz mean %.3f std %.3f'%(r.mean(),r.std())); r=a[...,0]-9.81*U[...,0]; print('ax - g ux mean %.3f std %.3f'%(r.mean(),r.std()))
