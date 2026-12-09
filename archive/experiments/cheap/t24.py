from sim import *
from load import logm
names=D['names']
dR=logm(np.einsum('nkji,nkjl->nkil',RT[:,:-1],RT[:,1:]))/DT
wy=dR[...,1]
b=np.load('bias_true.npy')[:,1]
g=W[:,1:,1]/DT
for i in range(0,N,5):
    x=wy[i]; pos=x[(x>0.6)&(x<0.7)]; neg=-x[(x<-0.6)&(x>-0.7)]
    gp=g[i][(g[i]-b[i]>0.6)&(g[i]-b[i]<0.7)]; gn=g[i][(g[i]-b[i]<-0.6)&(g[i]-b[i]>-0.7)]
    print(sets[i][:10],names[i][-10:],'true pos %.4f n %3d neg %.4f n %3d'%(np.median(pos) if len(pos) else 0,len(pos),np.median(neg) if len(neg) else 0,len(neg)), ' gyro-b pos %.4f neg %.4f'%(np.median(gp)-b[i] if len(gp) else 0, np.median(gn)-b[i] if len(gn) else 0))
