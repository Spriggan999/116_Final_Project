# direct translational-flow prototype: per frame LS for [rho*t (3), dw (3)] from sparse grid samples
import numpy as np, json, glob, os, sys
from load import qmat, Rci
F='/dev/shm/s3/feeds'
def expm(w):
    th=np.linalg.norm(w); 
    if th<1e-12: return np.eye(3)
    k=w/th; Kx=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(th)*Kx+(1-np.cos(th))*Kx@Kx
def run(d, GX=16, GY=12, step=2, rot=True, margin=10, gtrot=False, lag=1, obias=False, berr=0.0, online=0.0, oaxes=(1,1,1)):
    cfg=json.load(open(d+'/config.json')); fx,fy,cx,cy=cfg['fx'],cfg['fy'],cfg['cx'],cfg['cy']
    sh=open(d+'/shape.txt').read().split(); n=int(sh[0])
    fr=np.memmap(d+'/frames.g8',dtype=np.uint8,mode='r',shape=(n,240,320))
    imu=np.fromfile(d+'/imu.f64').reshape(-1,7); gt=np.fromfile(d+'/gt.f64').reshape(n,7)
    Wf=(imu[:n*10,4:7].reshape(n,10,3).sum(1)*0.005)@Rci.T
    R=qmat(gt[:,3:7])
    if obias:
        from load import logm
        dR=logm(np.einsum('nji,njk->nik',R[:-1],R[1:]))
        b=(Wf[1:]-dR).mean(0)-berr*0.05; Wf=Wf-b
    us=np.linspace(margin,319-margin,GX).round().astype(int); vs=np.linspace(margin,239-margin,GY).round().astype(int)
    U,V=np.meshgrid(us,vs); U=U.ravel(); V=V.ravel()
    x=(U-cx)/fx; y=(V-cy)/fy
    R=qmat(gt[:,3:7]); p=gt[:,:3]
    res=[]; bo=np.zeros(3)
    for k in range(lag,n):
        I0=fr[k-lag].astype(np.float32); I1=fr[k].astype(np.float32)
        g0=I0[V,U]; gx=(I0[V,np.minimum(U+step,319)]-I0[V,np.maximum(U-step,0)])/(2*step); gy=(I0[np.minimum(V+step,239),U]-I0[np.maximum(V-step,0),U])/(2*step)
        Rw=R[k-lag].T@R[k] if gtrot else expm(Wf[k-lag+1:k+1].sum(0)-bo*0.05*lag); P=np.stack([x,y,np.ones_like(x)])  # rotate: p' = Rw^T p
        Pp=Rw.T@P; xp=Pp[0]/Pp[2]; yp=Pp[1]/Pp[2]
        up=xp*fx+cx; vp=yp*fy+cy
        ur=np.clip(np.round(up).astype(int),0,319); vr=np.clip(np.round(vp).astype(int),0,239)
        I1s=I1[vr,ur]-gx*(ur-up)-gy*(vr-vp)
        It=I1s-g0
        ok=(up>2)&(up<317)&(vp>2)&(vp<237)&(np.abs(It)<40)
        # Jacobians in pixel units: du = fx*(...)
        Jt=np.stack([-fx*gx, -fy*gy, fx*gx*x+fy*gy*y],1)   # rho*t
        Jw=np.stack([fx*gx*x*y+fy*gy*(1+y*y), -fx*gx*(1+x*x)-fy*gy*x*y, fx*gx*y-fy*gy*x],1)
        J=np.concatenate([Jt,Jw],1) if rot else Jt
        J=J[ok]; r=-It[ok]
        H=J.T@J+np.eye(J.shape[1])*(1e-3*np.trace(J.T@J)/J.shape[1]+1e-6); b=J.T@r
        sol=np.linalg.solve(H,b)
        vc=R[k].T@(p[k]-p[k-lag])/0.05/lag
        if online>0 and rot: bo=bo-(0.05/online)*sol[3:]/(0.05*lag)*np.array(oaxes)
        bias_true=None
        res.append(np.concatenate([sol[:3], bo.copy() if online>0 else (sol[3:] if rot else np.zeros(3)), vc, [ok.sum()]]))
    return np.array(res)
if __name__=='__main__':
    sets=sys.argv[1].split(','); out=sys.argv[2]; kw=eval('dict('+(sys.argv[3] if len(sys.argv)>3 else '')+')')
    os.makedirs(out,exist_ok=True)
    for s in sets:
        for d in sorted(glob.glob(f'{F}/{s}/*')):
            o=f'{out}/{s}__{os.path.basename(d)}.npy'
            if os.path.exists(o): continue
            np.save(o,run(d,**kw)); print(o,flush=True)
