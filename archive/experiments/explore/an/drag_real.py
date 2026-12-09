"""drag_real.py FEED... : body-frame specific force (frame means) vs body velocity (GT), with intercept, all axes."""
import sys, json, numpy as np
from pathlib import Path
def q2m(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
for fd in sys.argv[1:]:
    f = Path(fd); sh = (f / 'shape.txt').read_text().split(); n = int(sh[0])
    gt = np.fromfile(f / 'gt.f64').reshape(n, 7); ft = np.fromfile(f / 'frame_times.f64'); imu = np.fromfile(f / 'imu.f64').reshape(-1, 7)
    Rci = np.array(json.loads((f / 'config.json').read_text())['T_cam_imu'])[:3, :3]
    Rw = np.einsum('ji,njk,kl->nil', Rci, q2m(gt[:, 3:]), Rci); p = gt[:, :3] @ Rci
    v = np.gradient(p, ft, axis=0); vb = np.einsum('nji,nj->ni', Rw, v)
    am = np.array([imu[(imu[:, 0] > ft[k-1]) & (imu[:, 0] <= ft[k]), 1:4].mean(0) for k in range(1, n)]); vb = vb[1:]
    ok = np.isfinite(am).all(1); am, vb = am[ok], vb[ok]
    out = []
    for i in range(3):
        X = np.c_[vb, np.ones(len(vb))]; c, *_ = np.linalg.lstsq(X, am[:, i], rcond=None); r = am[:, i] - X @ c
        out.append(f'f{i}: mean {am[:, i].mean():+6.2f} sd {am[:, i].std():.3f} k(v0,v1,v2) {c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f} R2 {1 - r.var() / am[:, i].var():.2f}')
    print(f.name, '|', ' | '.join(out))
