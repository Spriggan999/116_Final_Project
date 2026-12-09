from tune2 import *
B=np.load('Bsat.npy')
Vt=np.zeros_like(P); Vt[:,:-1]=(P[:,1:]-P[:,:-1])/DT
Vc=np.einsum('nkji,nkj->nki',RT,Vt)
fw=np.maximum(Vc[...,2],0)
def ema(x,tau,init=None):
    y=np.zeros_like(x); a=DT/tau; y[:,0]=x[:,0] if init is None else init
    for k in range(1,K): y[:,k]=y[:,k-1]+a*(x[:,k]-y[:,k-1])
    return y
def leaky_int(x,tau):
    y=np.zeros_like(x)
    for k in range(1,K): y[:,k]=y[:,k-1]*(1-DT/tau)+DT*x[:,k]
    return y
wy=np.abs(W[:,:,1])/DT
wx=W[:,:,0]/DT; wz=W[:,:,2]/DT
F={}
F['e025']=ema(wy,0.25,0.6); F['e1']=ema(wy,1.0,0.6); F['e3']=ema(wy,3.0,0.6)
straight=(F['e025']<0.3).astype(float)
ts=np.zeros((N,K)); 
for k in range(1,K): ts[:,k]=np.where(straight[:,k]>0,np.minimum(ts[:,k-1]+DT,5.0),0)
F['tstraight']=ts
for tp in [0.5,1.0,2.0]:
    th=leaky_int(wx,tp); F[f'pitch{tp}']=th
    F[f'vp{tp}']=leaky_int(9.81*th,2.0)
F['thr']=ema(np.linalg.norm(A,axis=-1)-9.81,0.5,0)
F['wxabs']=ema(np.abs(wx),0.5,0)
np.savez('feat.npz',**F)
if __name__=='__main__':
    for k,v in F.items():
        print(k,'corr with fwd speed %.3f'%np.corrcoef(v[:,20:].ravel(),fw[:,20:].ravel())[0,1])
