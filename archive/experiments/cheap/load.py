import numpy as np, json, os, glob
F='/dev/shm/s3/feeds'
SETS=['s3-dev','s3-test','s3-warehouse-dev','s3-warehouse-test','s3-forest-dev','s3-forest-test']
def flights(sets=SETS):
    out=[]
    for s in sets:
        for d in sorted(glob.glob(f'{F}/{s}/*')):
            sh=open(d+'/shape.txt').read().split(); n=int(sh[0]); m=int(sh[4])
            gt=np.fromfile(d+'/gt.f64').reshape(n,7); imu=np.fromfile(d+'/imu.f64').reshape(m,7)
            ft=np.fromfile(d+'/frame_times.f64'); cfg=json.load(open(d+'/config.json'))
            out.append(dict(set=s,name=os.path.basename(d),gt=gt,imu=imu,ft=ft,cfg=cfg))
    return out
def qmat(q):  # x y z w -> R (N,3,3)
    x,y,z,w=q[...,0],q[...,1],q[...,2],q[...,3]
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],-1).reshape(q.shape[:-1]+(3,3))
def logm(R):
    c=np.clip((np.trace(R,axis1=-2,axis2=-1)-1)/2,-1,1); th=np.arccos(c)
    v=np.stack([R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1)
    s=np.where(th<1e-8,0.5,th/(2*np.sin(np.maximum(th,1e-8))))
    return v*s[...,None]
Rci=np.array([[0,-1,0],[0,0,-1],[1,0,0.]])
