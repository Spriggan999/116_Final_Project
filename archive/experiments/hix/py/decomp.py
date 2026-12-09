# decomp.py ESTDIR [ESTDIR2] : decompose unaligned position error of cached estimates (dump.py) on their flights
import sys, numpy as np
from pathlib import Path
F=Path('/tmp/learned-94445/feeds')
def qmat(q):
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]
    R=np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1)
    return R.reshape(q.shape[:-1]+(3,3))
def rodr(axis,ang):
    k=axis/np.linalg.norm(axis); K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(ang)*K+(1-np.cos(ang))*K@K
def kabsch(A,B,scale=False,trans=False):
    ma=A.mean(0) if trans else 0*A[0]; mb=B.mean(0) if trans else 0*B[0]
    A0=A-ma; B0=B-mb
    H=A0.T@B0; U,S,Vt=np.linalg.svd(H); d=np.sign(np.linalg.det(Vt.T@U.T)); D=np.diag([1,1,d]); R=Vt.T@D@U.T
    s=(S*np.diag(D)).sum()/(A0*A0).sum() if scale else 1.0
    return lambda X: s*(X-ma)@R.T+mb, R, s
def rms(x): return np.sqrt((x**2).sum(-1).mean())
def gravity(fd,g,Rg,n):
    import json
    cfg=json.load(open(fd/'config.json')); T=np.array(cfg['T_cam_imu']); Rci=T[:3,:3]
    imu=np.fromfile(fd/'imu.f64').reshape(-1,7); ft=np.fromfile(fd/'frame_times.f64')
    # mean specific force per frame interval, camera frame -> c0
    idx=np.searchsorted(imu[:,0],ft+1e-6)
    f=np.array([imu[max(idx[k]-10,0):idx[k],1:4].mean(0) for k in range(n)])
    fc0=np.einsum('kij,jl,kl->ki',Rg,Rci,f)
    dt=np.median(np.diff(ft)); v=np.gradient(g,dt,axis=0); a=np.gradient(v,dt,axis=0)
    gv=(a-fc0)[5:-5].mean(0)   # gravity vector in c0
    return gv
def yaw_only(e,gt,gu):
    # rotation about gu through origin minimizing |R e - g|
    P=np.eye(3)-np.outer(gu,gu)
    ex=e@P; gx=gt@P
    b1=np.cross(gu,[1,0,0]); 
    if np.linalg.norm(b1)<.1: b1=np.cross(gu,[0,1,0])
    b1/=np.linalg.norm(b1); b2=np.cross(gu,b1)
    E=np.stack([ex@b1,ex@b2],1); G=np.stack([gx@b1,gx@b2],1)
    ang=np.arctan2((E[:,0]*G[:,1]-E[:,1]*G[:,0]).sum(),(E*G).sum())
    R=rodr(gu,ang); return e@R.T, np.degrees(ang)
def swing_twist(R,gu):
    # R = R_twist(about gu) * R_swing ; return twist(yaw) deg, swing(tilt) deg
    from math import atan2
    w=np.sqrt(max(0,1+np.trace(R)))/2
    if w<1e-6: return np.nan,np.nan
    v=np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]])/(4*w)
    p=(v@gu)*gu; qt=np.array([*p,w]); qt/=np.linalg.norm(qt)
    yaw=2*np.degrees(np.arctan2(np.linalg.norm(p)*np.sign(v@gu),w))
    tot=2*np.degrees(np.arccos(min(1,abs(w))))
    Rt=qmat(qt); Rs=Rt.T@R; tilt=np.degrees(np.arccos(np.clip((np.trace(Rs)-1)/2,-1,1)))
    return yaw, tilt
def analyze(estf,fd):
    n=int(open(fd/'shape.txt').read().split()[0])
    E=np.load(estf).astype(np.float64); G=np.fromfile(fd/'gt.f64').reshape(n,7)
    e=E[:,:3]; g=G[:,:3]; Rg=qmat(G[:,3:7]); Re=qmat(E[:,3:7]/np.linalg.norm(E[:,3:7],axis=1,keepdims=True))
    gv=gravity(fd,g,Rg,n); gu=gv/np.linalg.norm(gv)
    t=np.arange(n)/20.0
    r={}
    r['ate']=rms(e-g)
    s=(e*g).sum()/(e*e).sum(); r['scale']=s; r['ate_s']=rms(s*e-g)
    ey,yawang=yaw_only(e,g,gu); r['ate_yaw']=rms(ey-g); r['yaw_ang']=yawang
    sy=(ey*g).sum()/(ey*ey).sum(); r['ate_yaw_s']=rms(sy*ey-g)
    f,R,_=kabsch(e,g); r['ate_R']=rms(f(e)-g); yw,tl=swing_twist(R,gu); r['R_yaw']=yw; r['R_tilt']=tl
    f,_,_=kabsch(e,g,True); r['ate_Rs']=rms(f(e)-g)
    f,_,_=kabsch(e,g,False,True); r['ate_se3']=rms(f(e)-g)
    f,_,_=kabsch(e,g,True,True); r['ate_sim3']=rms(f(e)-g)
    d=e-g
    b=(d*t[:,None]).sum(0)/(t*t).sum(); r['ate_vb']=rms(d-np.outer(t,b)); r['vb']=np.linalg.norm(b)
    r['vb_vert']=b@gu
    # error vs time
    for T in (2,5,10,20,40,59): r[f'err{T}']=np.linalg.norm(d[int(T*20)-1])
    # orientation error in c0: Rerr = Re Rg^T  -> tilt/yaw over time
    for T in (5,30,59):
        k=int(T*20)-1; yw,tl=swing_twist(Re[k]@Rg[k].T,gu); r[f'oyaw{T}']=yw; r[f'otilt{T}']=tl
    # gravity check: est gravity unknown; tilt from orientation error ~ frozen c0 tilt error
    r['len']=np.linalg.norm(np.diff(g,axis=0),axis=1).sum(); r['ext']=np.linalg.norm(g,axis=1).max()
    r['speed']=r['len']/(n/20)
    # startup: ATE if the first 5 s error were removed as a constant offset applied thereafter
    k5=100; d2=d.copy(); d2[k5:]-=d[k5]; r['ate_off5']=rms(d2)
    return r
def load(estdir):
    rows=[]
    for p in sorted(Path(estdir).glob('*.npy')):
        s,fl=p.stem.split('__'); rows.append((s,fl,analyze(p,F/s/fl)))
    return rows
if __name__=='__main__':
    rows=load(sys.argv[1])
    keys=['ate','ate_s','ate_yaw','ate_yaw_s','ate_R','ate_Rs','ate_se3','ate_sim3','ate_vb','ate_off5','scale','yaw_ang','R_yaw','R_tilt','vb','vb_vert','err2','err5','err10','err20','err40','err59','oyaw5','otilt5','oyaw30','otilt30','oyaw59','otilt59','speed','ext']
    import collections
    grp=collections.OrderedDict()
    for s,fl,r in rows: grp.setdefault(s,[]).append(r)
    grp['ALL']=[r for s,fl,r in rows]
    print('%-16s'%'set'+' '.join('%8s'%k[:8] for k in keys))
    for s,rs in grp.items():
        vals=[]
        for k in keys:
            x=np.array([r[k] for r in rs]);
            if k in('scale',): v=np.exp(np.mean(np.log(np.abs(x))))
            elif k in('yaw_ang','R_yaw','oyaw5','oyaw30','oyaw59','vb_vert'): v=np.mean(np.abs(x))
            else: v=np.nanmean(x)
            vals.append(v)
        print('%-16s'%(s+'(%d)'%len(rs))+' '.join('%8.3f'%v for v in vals))
    if len(sys.argv)>2 and sys.argv[2]=='-v':
        for s,fl,r in rows: print('%-16s %-30s'%(s[:16],fl[-30:])+' '.join('%7.3f'%r[k] for k in keys))
