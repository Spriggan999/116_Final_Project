from sim import *
from load import logm
dR=logm(np.einsum('nkji,nkjl->nkil',RT[:,:-1],RT[:,1:]))/DT
wy=dR[...,1]
h,edges=np.histogram(wy.ravel(),bins=np.arange(0.55,0.75,0.005))
for c,v in zip((edges[:-1]+edges[1:])/2,h): print('%6.4f %6d %s'%(c,v,'#'*(v//200)))
h,edges=np.histogram(-wy.ravel(),bins=np.arange(0.55,0.75,0.005))
print('negative side')
for c,v in zip((edges[:-1]+edges[1:])/2,h): print('%6.4f %6d %s'%(c,v,'#'*(v//200)))
# per-group / per flight peak location
for i in range(0,N,11):
    x=wy[i]; pos=x[(x>0.55)&(x<0.75)]; neg=-x[(x<-0.55)&(x>-0.75)]
    print(sets[i],names[i][-10:],'pos median %.4f n %d  neg median %.4f n %d'%(np.median(pos) if len(pos) else 0,len(pos),np.median(neg) if len(neg) else 0,len(neg)))
