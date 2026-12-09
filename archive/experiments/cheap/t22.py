from sim import *
from load import logm
dR=logm(np.einsum('nkji,nkjl->nkil',RT[:,:-1],RT[:,1:]))/DT   # true rate cam frame
wy=dR[...,1]
h,edges=np.histogram(wy.ravel(),bins=np.arange(-1.0,1.01,0.05))
for c,v in zip((edges[:-1]+edges[1:])/2,h): print('%5.2f %6d %s'%(c,v,'#'*(v//400)))
print('frac |wy|<0.02: %.3f'%(np.abs(wy)<0.02).mean(), ' <0.05: %.3f'%(np.abs(wy)<0.05).mean())
