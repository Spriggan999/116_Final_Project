"""imufit.py FEED... : fit gyro/accel bias + gravity (world = c0 camera frame rotated to IMU axes) from GT vs IMU."""
import sys, json, numpy as np
from pathlib import Path

def q2m(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
def logm(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / 2
    return v * (th / np.sin(th) if th > 1e-9 else 1.0)
def load(f):
    f = Path(f); n = int((f/'shape.txt').read_text().split()[0])
    gt = np.fromfile(f/'gt.f64').reshape(n, 7); ft = np.fromfile(f/'frame_times.f64'); imu = np.fromfile(f/'imu.f64').reshape(-1, 7)
    T = np.array(json.loads((f/'config.json').read_text())['T_cam_imu']); Rci = T[:3, :3]
    return gt, ft, imu, Rci
def fit(f):
    gt, ft, imu, Rci = load(f); n = len(ft)
    Rc = q2m(gt[:, 3:])
    Rw = np.einsum('ji,njk,kl->nil', Rci, Rc, Rci)   # R_w_ik, w = imu0 axes
    p = gt[:, :3] @ Rci                                # Rci^T p
    dt = np.diff(ft)
    # gyro
    w_true = np.array([logm(Rw[k].T @ Rw[k+1]) / dt[k] for k in range(n-1)])
    gm = np.array([imu[(imu[:,0] > ft[k]+1e-6) & (imu[:,0] <= ft[k+1]+1e-6), 4:].mean(0) for k in range(n-1)])
    rg = gm - w_true
    # accel: second difference at frame k uses k-1,k,k+1; imu mean over (t_{k-1}, t_{k+1}] (approx)
    A = []; Y = []
    for k in range(1, n-1):
        aw = (p[k+1] - 2*p[k] + p[k-1]) / (dt[k]*dt[k-1])
        m = (imu[:,0] > ft[k-1]+1e-6) & (imu[:,0] <= ft[k+1]+1e-6)
        fm = imu[m, 1:4].mean(0)
        R = Rw[k]
        # fm = R^T aw - R^T g + b  -> [ -R^T  I ] [g;b] = fm - R^T aw
        A.append(np.hstack([-R.T, np.eye(3)])); Y.append(fm - R.T @ aw)
    A = np.vstack(A); Y = np.concatenate(Y)
    x, *_ = np.linalg.lstsq(A, Y, rcond=None)
    res = (Y - A @ x).reshape(-1, 3)
    # gravity-only fit with b=0
    x0, *_ = np.linalg.lstsq(A[:, :3], Y, rcond=None); res0 = (Y - A[:, :3] @ x0).reshape(-1, 3)
    q = lambda r: np.sqrt((r**2).mean(0))
    return dict(bg=rg.mean(0), bg_sd=rg.std(0), bg_drift=rg[:n//2].mean(0)-rg[n//2:].mean(0), g=x[:3], gnorm=np.linalg.norm(x[:3]), ba=x[3:],
                res=q(res), g0=x0, g0norm=np.linalg.norm(x0), res0=q(res0), g_init_imu=imu[(imu[:,0]<=ft[0]+1e-6)][-10:,1:4].mean(0))
for f in sys.argv[1:]:
    r = fit(f); print(Path(f).parent.name, Path(f).name)
    for k, v in r.items(): print('  ', k, np.round(v, 4))
