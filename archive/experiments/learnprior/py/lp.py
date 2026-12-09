"""Shared loader / body-frame ground truth / cheap-model twin for the learned priors."""
import numpy as np, glob, json, os
L = '/var/tmp/realism-94445/learnprior'
def qmat(q):  # x y z w -> R
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(q.shape[:-1]+(3,3))
def logm(R):
    c=np.clip((np.trace(R,axis1=-2,axis2=-1)-1)/2,-1,1); th=np.arccos(c)
    v=np.stack([R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1)
    s=np.where(th<1e-8,0.5,th/(2*np.sin(np.maximum(th,1e-8))))
    return v*s[...,None]
def kind(scene):
    s=str(scene)
    return 'room' if ('ProcTHOR' in s or 'MH_' in s) else ('wh' if 'warehouse' in s else 'forest')
def load_npz(f):
    d=np.load(f); camw=d['camw'].astype(np.float64); Tbc=d['Tbc']
    if 'imu16' in d:
        m=d['imu16'].astype(np.float64); imu=np.column_stack([float(d['t0'])+0.005*np.arange(len(m)), m])
    else: imu=d['imu'].astype(np.float64)
    Rwc=qmat(camw[:,3:7]); pwc=camw[:,:3]
    Rwb=Rwc@Tbc[:3,:3].T; pwb=pwc-np.einsum('nij,j->ni',Rwb,Tbc[:3,3])
    return dict(name=os.path.basename(f)[:-4], imu=imu, gt=d['gt'].astype(np.float64), Tbc=Tbc,
                Rwb=Rwb, pwb=pwb, tier=str(d['tier']), scene=str(d['scene']), kind=kind(d['scene']))
def load_feed(dirn):
    sh=open(dirn+'/shape.txt').read().split(); n=int(sh[0]); m=int(sh[4])
    gt=np.fromfile(dirn+'/gt.f64').reshape(n,7); imu=np.fromfile(dirn+'/imu.f64').reshape(m,7)
    cfg=json.load(open(dirn+'/config.json')); Tci=np.array(cfg['T_cam_imu']); Tbc=np.linalg.inv(Tci)
    # world := camera-0 frame; body poses from T_c0_ck
    Rc=qmat(gt[:,3:7]); Rwb=Rc@Tbc[:3,:3].T; pwb=gt[:,:3]-np.einsum('nij,j->ni',Rwb,Tbc[:3,3])
    nm=os.path.basename(dirn)
    return dict(name=nm, imu=imu, gt=gt, Tbc=Tbc, Rwb=Rwb, pwb=pwb, tier='?', scene=nm, kind=kind(nm), cfg=cfg)
def gravity_world(fl):
    """world 'up' direction: mean specific force direction in world frame (accelerometer ~ +up on average)."""
    a=fl['imu'][:,1:4].reshape(-1,10,3).mean(1); up=np.einsum('nij,nj->ni',fl['Rwb'],a).mean(0); return up/np.linalg.norm(up)
def body_targets(fl):
    """per frame: v_world (central diff), forward/lateral/vertical velocity in the gravity-aligned body (yaw) frame,
    true yaw-rate about up (rad/s), true body-z gyro rate."""
    p=fl['pwb']; n=len(p); v=np.zeros_like(p); v[1:-1]=(p[2:]-p[:-2])*10; v[0]=(p[1]-p[0])*20; v[-1]=(p[-1]-p[-2])*20
    up=gravity_world(fl); bx=fl['Rwb'][:,:,0]; f=bx-np.outer(bx@up,up); f/=np.linalg.norm(f,axis=1,keepdims=True); l=np.cross(up,f)
    vf=(v*f).sum(1); vl=(v*l).sum(1); vu=v@up
    return dict(v=v, vf=vf, vl=vl, vu=vu, up=up, fwd=f)
def frame_imu(fl):
    """(N,10,6) imu rows per frame (frame k gets rows 10k..10k+9)."""
    return fl['imu'][:,1:7].reshape(-1,10,6)
