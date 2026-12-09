from load import *
fl=flights()
for f in fl[::3]:
    gt=f['gt']; imu=f['imu']
    R=qmat(gt[:,3:7])
    dR=logm(np.einsum('nji,njk->nik',R[:-1],R[1:]))/0.05
    g=imu[:,4:7].reshape(-1,10,3).mean(1)[1:]@Rci.T
    a=imu[:,1:4].reshape(-1,10,3).mean(1)
    bias=(g-dR).mean(0)
    p=gt[:,:3]; acc=(p[2:]-2*p[1:-1]+p[:-2])/0.05**2
    fc0=np.einsum('nij,nj->ni',R[1:-1],a[1:-1]@Rci.T)
    grav=(acc-fc0).mean(0)
    lat=np.abs(a[:,:2]).mean(0)
    v=np.diff(p,axis=0)/0.05; fwd=R[1:,:,2]
    sp=np.linalg.norm(v,axis=1); cosang=(v*fwd).sum(1)/np.maximum(sp,1e-6)
    vc=np.einsum('nji,nj->ni',R[1:],v)
    print(f"{f['set'][3:8]:5s} {f['name'][-9:]} gb {np.round(bias,3)} gdir {np.round(grav/np.linalg.norm(grav),2)} latf {np.round(lat,2)} az {a[:,2].mean():.2f} cosfwd {np.median(cosang[sp>0.3]):.2f} vcam {np.round(vc.mean(0),2)} sp {sp.mean():.2f}/{sp.max():.2f} w {np.linalg.norm(dR,axis=1).mean():.2f}")
