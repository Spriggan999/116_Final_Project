import numpy as np, json, sys
exec(open('roterr.py').read().split('b=sys.argv[1]')[0])
for d in sys.argv[1:]:
    c=json.load(open(d+'/config.json')); T=np.array(c['T_cam_imu']); Rci=T[:3,:3]  # p_cam = Rci p_imu
    ft=np.fromfile(d+'/frame_times.f64'); g=np.fromfile(d+'/gt.f64').reshape(-1,7); imu=np.fromfile(d+'/imu.f64').reshape(-1,7)
    R=q2m(g[:,3:7])  # c0 <- cam
    rel=R[:-1].transpose(0,2,1)@R[1:]; w_cam=logm(rel)/np.diff(ft)[:,None]
    w_imu=w_cam@Rci   # Rci^T w_cam
    gm=np.array([imu[(imu[:,0]>ft[k])&(imu[:,0]<=ft[k+1]),4:7].mean(0) for k in range(len(ft)-1)])
    b=gm-w_imu
    print(d.split('/')[-1], 'bias mean', np.round(b.mean(0),4), 'first10s', np.round(b[:200].mean(0),4), 'last10s', np.round(b[-200:].mean(0),4))
