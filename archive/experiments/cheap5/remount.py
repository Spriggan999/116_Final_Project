"""remount.py MOUNT SET... : host feeds re-expressed for another camera mount (IMU-only models ignore the images).
MOUNT = name:qw,qx,qy,qz[:px,py,pz] (HyperDrone mount: quaternion maps camera FLU axes into the body frame).
Writes FEEDS/<SET>-<name>/<flight>/ with symlinked frames/imu/times, new config.json (T_cam_imu) and gt.f64 (T_c0_ck)."""
import json, os, sys
from pathlib import Path
import numpy as np
FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')
def qmat(x, y, z, w):
    n = np.sqrt(x*x+y*y+z*z+w*w); x, y, z, w = x/n, y/n, z/n, w/n
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def mount_T_body_camera(q, p):   # same construction as viobench simulation.mount_to_body_camera
    w, x, y, z = q; R = qmat(x, y, z, w); f = R[:, 0] / np.linalg.norm(R[:, 0]); up = R[:, 2]
    r = np.cross(f, up); r /= np.linalg.norm(r); d = np.cross(f, r)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2] = r, d, f; T[:3, 3] = p; return T
def pose_T(v):
    x, y, z, qx, qy, qz, qw = v; T = np.eye(4); T[:3, :3] = qmat(qx, qy, qz, qw); T[:3, 3] = (x, y, z); return T
def T_pose(T):
    R = T[:3, :3]; tr = np.trace(R)
    if tr > 0: s = 2*np.sqrt(tr+1); w = s/4; x = (R[2,1]-R[1,2])/s; y = (R[0,2]-R[2,0])/s; z = (R[1,0]-R[0,1])/s
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0: s = 2*np.sqrt(1+R[0,0]-R[1,1]-R[2,2]); x = s/4; y = (R[0,1]+R[1,0])/s; z = (R[0,2]+R[2,0])/s; w = (R[2,1]-R[1,2])/s
        elif i == 1: s = 2*np.sqrt(1+R[1,1]-R[0,0]-R[2,2]); y = s/4; x = (R[0,1]+R[1,0])/s; z = (R[1,2]+R[2,1])/s; w = (R[0,2]-R[2,0])/s
        else: s = 2*np.sqrt(1+R[2,2]-R[0,0]-R[1,1]); z = s/4; x = (R[0,2]+R[2,0])/s; y = (R[1,2]+R[2,1])/s; w = (R[1,0]-R[0,1])/s
    return [*T[:3, 3], x, y, z, w]
spec = sys.argv[1].split(':'); name = spec[0]; q = [float(v) for v in spec[1].split(',')]
p = [float(v) for v in spec[2].split(',')] if len(spec) > 2 else [0.0, 0.0, 0.0]
Tbc_new = mount_T_body_camera(q, p); Tcb_new = np.linalg.inv(Tbc_new)
for s in sys.argv[2:]:
    for fl in sorted(d for d in (FEEDS / s).iterdir() if (d / 'frames.g8').exists()):
        out = FEEDS / f'{s}-{name}' / fl.name
        if (out / 'gt.f64').exists(): continue
        out.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((fl / 'config.json').read_text())
        Tcb_old = np.array(cfg['T_cam_imu'], float).reshape(4, 4); Tbc_old = np.linalg.inv(Tcb_old)
        gt = np.fromfile(fl / 'gt.f64').reshape(-1, 7)
        new = [T_pose(Tcb_new @ (Tbc_old @ pose_T(v) @ Tcb_old) @ Tbc_new) for v in gt]
        for f in ('frames.g8', 'frame_times.f64', 'imu.f64', 'shape.txt'):
            if not (out / f).exists(): os.symlink(fl / f, out / f)
        cfg['T_cam_imu'] = Tcb_new.tolist()
        (out / 'config.json').write_text(json.dumps(cfg))
        np.asarray(new, float).tofile(out / 'gt.f64.tmp'); os.replace(out / 'gt.f64.tmp', out / 'gt.f64')
    print(s, name, 'row1', np.round(Tcb_new[1], 4))
