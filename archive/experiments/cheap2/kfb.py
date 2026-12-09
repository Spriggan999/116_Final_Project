from common import *
from load import logm
D=s3(); P=D['P']; N,K=P.shape[:2]; W=D['W']; A=D['A']; B=D['B']; R=qmat(D['Q'])
Vc=targets(D)
dR=np.einsum('nkji,nkjl->nkil',R[:,:-1],R[:,1:]); wt=np.zeros_like(W); wt[:,1:]=logm(dR)   # true rot vec over (k-1,k]
bt=ema(((W-wt)/DT)[...,0],5.0,0),ema(((W-wt)/DT)[...,2],5.0,0)
print('true bias x,z std over flights', np.std(((W-wt)/DT)[:,1:,0].mean(1)), np.std(((W-wt)/DT)[:,1:,2].mean(1)))
np.save('btrue_xz.npy',np.stack(bt,-1))
def kfv(meas,bx,bz,ms=1.0,lxs=0.5,qu=0.003,qv=0.1,leak=0.0,uinit=0.05):
    # state [ux,uz,vx,vz]; bias given
    x=np.zeros((N,4)); Pc=np.tile(np.diag([uinit**2,uinit**2,0.25,0.25]),(N,1,1)); out=np.zeros((N,K,2)); I=np.eye(4)
    Q=np.diag([qu**2,qu**2,qv**2,qv**2])*DT
    for k in range(K):
        w=W[:,k]/DT; wy=w[:,1]-B[:,k]; wx=w[:,0]-bx[:,k]; wz=w[:,2]-bz[:,k]; g=9.81
        ux,uz,vx,vz=x.T
        x=np.stack([ux+DT*(wz-wy*uz), uz+DT*(-wx+wy*ux), vx+DT*(g*ux-wy*vz)-leak*DT*vx, vz+DT*(g*uz+wy*vx)-leak*DT*vz],1)
        F=np.tile(I,(N,1,1)); F[:,0,1]=-DT*wy; F[:,1,0]=DT*wy; F[:,2,0]=DT*g; F[:,2,3]=-DT*wy; F[:,3,1]=DT*g; F[:,3,2]=DT*wy; F[:,2,2]-=leak*DT; F[:,3,3]-=leak*DT
        Pc=F@Pc@F.transpose(0,2,1)+Q
        for idx,z,s in [(3,meas[:,k],ms),(2,0*meas[:,k],lxs)]:
            if s is None: continue
            S=Pc[:,idx,idx]+s*s; Kg=Pc[:,:,idx]/S[:,None]; rr=z-x[:,idx]; x=x+Kg*rr[:,None]; Pc=Pc-Kg[:,:,None]*Pc[:,idx,None,:]
        out[:,k]=x[:,2:]
    return out
if __name__=='__main__':
    gp=1.1*np.load(CH+'gp_pred_s3_aug.npy'); base=follow(D,gp); report('gp',base,D)
    z=np.zeros((N,K))
    for nm,(bx,bz) in [('truebias',bt),('zerobias',(z,z))]:
        for ms,qu,qv in [(1.0,0.003,0.1),(2.0,0.003,0.1),(1.0,0.01,0.1),(1.0,0.003,0.3)]:
            o=kfv(gp,bx,bz,ms=ms,qu=qu,qv=qv)
            c=np.corrcoef(o[...,1].ravel(),Vc[...,2].ravel())[0,1]
            report(f'{nm} ms{ms} qu{qu} qv{qv} c{c:.2f}',follow(D,o[...,1]),D,base); report('   +lat',follow(D,o[...,1],lat=o[...,0]),D,base)
