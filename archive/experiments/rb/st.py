import numpy as np, sys, glob, os
for d in sorted(glob.glob(sys.argv[1]+'/*/')):
    gt=np.fromfile(d+'gt.f64').reshape(-1,7); imu=np.fromfile(d+'imu.f64').reshape(-1,7)
    v=np.linalg.norm(np.diff(gt[:,:3],axis=0),axis=1)*20
    a0=imu[:10,1:4].mean(0); g0=imu[:10,4:7].mean(0)
    print(os.path.basename(d[:-1]), 'v0 %.2f v1s %.2f vmean %.2f vmax %.2f rms %.1f'%(v[0],v[19],v.mean(),v.max(),np.sqrt((gt[:,:3]**2).sum(1).mean())), 'a0',np.round(a0,2),'|g0| %.2f'%np.linalg.norm(g0))
