"""gyrolag.py SET... : effective time offset of the gyro vs GT rotation: frame-mean gyro - bg - GT rate = tau * GT angular accel."""
import sys, json, numpy as np
from pathlib import Path
FE = Path('/tmp/learned-94445/feeds'); OR = Path('/tmp/or2-94445/imu')
def q2m(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
def logm(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c); v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / 2
    return v * (th / np.sin(th) if th > 1e-9 else 1.0)
for s in sys.argv[1:]:
    X = []; Y = []
    for f in sorted((FE / s).iterdir()):
        js = OR / f'{s}__{f.name}.json'
        if not js.exists(): continue
        bg = np.array(json.loads(js.read_text())['bg']); n = int((f / 'shape.txt').read_text().split()[0])
        gt = np.fromfile(f / 'gt.f64').reshape(n, 7); ft = np.fromfile(f / 'frame_times.f64'); imu = np.fromfile(f / 'imu.f64').reshape(-1, 7)
        Rci = np.array(json.loads((f / 'config.json').read_text())['T_cam_imu'])[:3, :3]
        Rw = np.einsum('ji,njk,kl->nil', Rci, q2m(gt[:, 3:]), Rci); dt = np.diff(ft)
        rv = np.array([logm(Rw[k].T @ Rw[k+1]) for k in range(n - 1)]) / dt[:, None]
        gm = np.array([imu[(imu[:, 0] > ft[k] + 1e-6) & (imu[:, 0] <= ft[k+1] + 1e-6), 4:].mean(0) for k in range(n - 1)]) - bg
        acc = (rv[2:] - rv[:-2]) / (dt[1:-1, None] * 2)
        X.append(acc[30:].ravel()); Y.append((gm[1:-1] - rv[1:-1])[30:].ravel())
    X = np.concatenate(X); Y = np.concatenate(Y); tau = (X @ Y) / (X @ X)
    print(f'{s}: tau {1000 * tau:+.2f} ms  (sd ang.acc {X.std():.2f} rad/s^2, resid sd {Y.std():.4f}, explained {100 * (1 - (Y - tau * X).var() / Y.var()):.1f}%)')
