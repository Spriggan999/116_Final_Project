from sim import *
ref=ate(const())
g=np.array([0,9.81,0])
# true acceleration from oracle attitude + accel
Aw=np.einsum('nkij,nkj->nki',RT,A)+g   # frame-mean specific force rotated (approx; attitude at frame end)
def run(tau_v,lam,Aw=Aw):
    p=np.zeros((N,3)); v=np.zeros((N,3)); out=np.zeros_like(P)
    for k in range(K):
        out[:,k]=p
        v=v+DT*Aw[:,k]; 
        if tau_v>0: v=v-DT/tau_v*v
        p=p+DT*(v-lam*(p-C0))
    return out
V=np.zeros_like(P); V[:,1:]=(P[:,1:]-P[:,:-1])/DT
acc=np.zeros_like(P); acc[:,1:]=(V[:,1:]-V[:,:-1])/DT
print('accel residual rms per axis',np.sqrt(((Aw[:,2:]-acc[:,2:])**2).mean((0,1))), 'mean', (Aw[:,2:]-acc[:,2:]).mean((0,1)))
for tv in [0,2,5,10]:
    for lam in [0,0.02,0.05]:
        report(ate(run(tv,lam)),f'oracleR accel tv{tv} lam{lam}',ref)
