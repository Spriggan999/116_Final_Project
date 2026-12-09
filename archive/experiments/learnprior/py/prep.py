"""Per-flight compact cache: z-up gravity-aligned IMU (per-frame means), body IMU means, yaw, true velocity.
usage: prep.py SPLIT   (data/SPLIT/*.npz -> cache/SPLIT.npz)   or prep.py --feeds SETNAME DIR... (existing feed sets)"""
import numpy as np, glob, sys, os
from lp import *
def rot_to_z(up):
    z=np.array([0,0,1.]); v=np.cross(up,z); s=np.linalg.norm(v); c=up@z
    if s<1e-9: return np.eye(3)
    K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])/s; th=np.arctan2(s,c)
    return np.eye(3)+np.sin(th)*K+(1-np.cos(th))*K@K
def one(fl):
    T=body_targets(fl); Ru=rot_to_z(T['up'])
    Rzb=np.einsum('ij,njk->nik',Ru,fl['Rwb'])          # body -> z-up world
    m=frame_imu(fl).mean(1)                            # (N,6) body accel, gyro
    aw=np.einsum('nij,nj->ni',Rzb,m[:,:3]); ww=np.einsum('nij,nj->ni',Rzb,m[:,3:])
    bx=Rzb[:,:,0]; yaw=np.arctan2(bx[:,1],bx[:,0])
    vw=T['v']@Ru.T
    return dict(aw=aw.astype(np.float32), ww=ww.astype(np.float32), yaw=yaw.astype(np.float32), vw=vw.astype(np.float32),
                bm=m.astype(np.float32), gz=fl['imu'][:,6].astype(np.float32), az=fl['imu'][:,3].astype(np.float32),
                vf=T['vf'].astype(np.float32), pos=fl['gt'][:,:3].astype(np.float32), Rcb=fl['Tbc'][:3,:3].T.astype(np.float32),
                Rzb=Rzb.astype(np.float32))
def save(out, flights, names, kinds, cfgs):
    keys=flights[0].keys(); D={k: np.stack([f[k] for f in flights]) for k in keys}
    np.savez(out, names=np.array(names), kinds=np.array(kinds), cfgs=np.array(cfgs), **D)
if __name__=='__main__':
    os.makedirs(L+'/cache',exist_ok=True)
    if sys.argv[1]=='--feeds':
        name=sys.argv[2]; dirs=[d for p in sys.argv[3:] for d in sorted(glob.glob(p))]
        fl=[]; nm=[]; kd=[]; cf=[]
        for d in dirs:
            f=load_feed(d)
            if len(f['gt'])!=1200: continue
            fl.append(one(f)); nm.append(os.path.basename(os.path.dirname(d))+'/'+os.path.basename(d)); kd.append(f['kind']); cf.append(os.path.basename(os.path.dirname(d)))
        save(f'{L}/cache/{name}.npz', fl, nm, kd, cf); print(name, len(fl))
    else:
        sp=sys.argv[1]; files=sorted(glob.glob(f'{L}/data/{sp}/*.npz'))
        fl=[]; nm=[]; kd=[]; cf=[]
        for f in files:
            x=load_npz(f); fl.append(one(x)); nm.append(x['name']); kd.append(x['kind'])
            parts=x['name'].split('-'); cf.append(parts[-3])
        save(f'{L}/cache/{sp}.npz', fl, nm, kd, cf); print(sp, len(fl))
