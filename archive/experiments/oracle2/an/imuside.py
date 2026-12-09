"""imuside.py OUT SET... : per sim feed, GT-derived IMU side data (world = IMU axes at feed frame 0):
  OUT/<set>__<flight>.json  bg, ba (constant fit), g (gravity, |g| 9.81, fitted direction), gfit (fitted vector)
  OUT/<set>__<flight>.imu   noise-free bias-free IMU rows (same times as imu.f64): gyro piecewise constant per frame interval
                            = log(R_k^T R_k+1)/dt, accel = R(t)^T (a(t) - g) with a(t) from a natural cubic spline through GT positions."""
import sys, json, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
FE = Path('/tmp/learned-94445/feeds')
def q2m(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
def logm(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / 2
    return v * (th / np.sin(th) if th > 1e-9 else 1.0)
def expm(w):
    th = np.linalg.norm(w); K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12: return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th**2 * K @ K
def spline2(t, y):   # natural cubic spline second derivatives M at knots (y: n x d)
    n = len(t); h = np.diff(t); A = np.zeros((n, n)); r = np.zeros((n, y.shape[1])); A[0, 0] = A[-1, -1] = 1
    for i in range(1, n - 1):
        A[i, i-1] = h[i-1]; A[i, i] = 2 * (h[i-1] + h[i]); A[i, i+1] = h[i]
        r[i] = 6 * ((y[i+1] - y[i]) / h[i] - (y[i] - y[i-1]) / h[i-1])
    return np.linalg.solve(A, r)
def one(job):
    s, f, out = job
    d = FE / s / f; n = int((d / 'shape.txt').read_text().split()[0])
    gt = np.fromfile(d / 'gt.f64').reshape(n, 7); ft = np.fromfile(d / 'frame_times.f64'); imu = np.fromfile(d / 'imu.f64').reshape(-1, 7)
    Rci = np.array(json.loads((d / 'config.json').read_text())['T_cam_imu'])[:3, :3]
    Rw = np.einsum('ji,njk,kl->nil', Rci, q2m(gt[:, 3:]), Rci); p = gt[:, :3] @ Rci
    dt = np.diff(ft)
    rv = np.array([logm(Rw[k].T @ Rw[k+1]) for k in range(n - 1)])
    gm = np.array([imu[(imu[:, 0] > ft[k] + 1e-6) & (imu[:, 0] <= ft[k+1] + 1e-6), 4:].mean(0) for k in range(n - 1)])
    bg = (gm - rv / dt[:, None]).mean(0)
    A = []; Y = []
    for k in range(1, n - 1):
        aw = 2 * ((p[k+1] - p[k]) / dt[k] - (p[k] - p[k-1]) / dt[k-1]) / (dt[k] + dt[k-1])
        m = (imu[:, 0] > ft[k-1] + 1e-6) & (imu[:, 0] <= ft[k+1] + 1e-6); fm = imu[m, 1:4].mean(0)
        A.append(np.hstack([-Rw[k].T, np.eye(3)])); Y.append(fm - Rw[k].T @ aw)
    x, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(Y), rcond=None)
    gfit, ba = x[:3], x[3:]; g = 9.81 * gfit / np.linalg.norm(gfit)
    M = spline2(ft, p)
    clean = imu.copy()
    for i in range(len(imu)):
        t = imu[i, 0]; tm = t - 0.0025   # midpoint of the sample's preceding interval (200 Hz)
        k = int(np.clip(np.searchsorted(ft, tm) - 1, 0, n - 2))
        if tm <= ft[0]: a = np.zeros(3); R = Rw[0]; w = np.zeros(3)
        elif tm >= ft[-1]: a = np.zeros(3); R = Rw[-1]; w = np.zeros(3)
        else:
            h = dt[k]; u = (tm - ft[k]); a = M[k] * (h - u) / h + M[k+1] * u / h
            w = rv[k] / h; R = Rw[k] @ expm(w * u)
        clean[i, 1:4] = R.T @ (a - g); clean[i, 4:7] = w
    clean.tofile(Path(out) / f'{s}__{f}.imu')
    # validation: frame-mean residual of measured - bias vs clean (white noise level ~0.063 / 0.022)
    res_a = []; res_g = []
    for k in range(n - 1):
        m = (imu[:, 0] > ft[k] + 1e-6) & (imu[:, 0] <= ft[k+1] + 1e-6)
        res_a.append(imu[m, 1:4].mean(0) - ba - clean[m, 1:4].mean(0)); res_g.append(imu[m, 4:].mean(0) - bg - clean[m, 4:].mean(0))
    ra = np.sqrt((np.array(res_a)[30:] ** 2).mean(0)); rg = np.sqrt((np.array(res_g)[30:] ** 2).mean(0))
    js = dict(bg=bg.tolist(), ba=ba.tolist(), g=g.tolist(), gfit=gfit.tolist(), res_acc=ra.tolist(), res_gyr=rg.tolist())
    (Path(out) / f'{s}__{f}.json').write_text(json.dumps(js))
    return s, f, ra.mean(), rg.mean(), np.linalg.norm(gfit)
if __name__ == '__main__':
    out = sys.argv[1]; Path(out).mkdir(parents=True, exist_ok=True)
    jobs = [(s, d.name, out) for s in sys.argv[2:] for d in sorted((FE / s).iterdir()) if (d / 'frames.g8').exists()]
    with ProcessPoolExecutor(2) as p:
        for r in p.map(one, jobs): print(*r[:2], 'res_acc %.4f res_gyr %.4f |g| %.3f' % r[2:])
