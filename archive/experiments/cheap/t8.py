from vis import *
ref=ate(const())
T2=loadvis('out_l2',2)
Vt=np.zeros_like(P); Vt[:,1:]=(P[:,1:]-P[:,:-1])/(DT)
Vc=np.einsum('nkji,nkj->nki',RT,Vt)
report(ate(pipe(Vc,RT,'A',s=0.6,tau=0.05)),'true Vc A',ref)
report(ate(pipe(Vc,RT,'A',s=0.6,tau=0.5)),'true Vc A tau.5',ref)
report(ate(pipe(T2,RT,'A',s=0.6,tau=0.05)),'T2 A tau.05',ref)
# per flight mean drift direction
e=pipe(T2,RT,'A',s=0.6,tau=0.5)
print('final pos err examples', (e[:5,-1]-P[:5,-1]).round(1))
print('est final', e[:5,-1].round(1), 'true final', P[:5,-1].round(1))
