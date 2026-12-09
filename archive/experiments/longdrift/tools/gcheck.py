"""gcheck.py EST_DIR: gravity consistency of GT vs est rotations: mean specific force over 10 s blocks rotated into c0 by each;
prints the angle (deg) of each block's up vector vs the first-block up (GT | EST). If GT drifts, GT tilt is inconsistent with the IMU."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
d = Path(sys.argv[1])
for f in sorted(d.glob('*.f64')):
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); Rg = np.einsum('ji,njk->nik', R[0], R); Re = diag.q2m(est[:, 3:7])
    # per frame: mean of the 10 IMU rows in the frame interval
    idx = np.searchsorted(imu[:, 0], ft); a = np.array([imu[max(0, i - 10):max(1, i), 1:4].mean(0) for i in idx])
    ac = a @ Rci.T   # specific force in camera frame
    G = (gt[:, :3] - gt[0, :3]) @ R[0]; E = est[:, :3]
    acc = lambda P: np.gradient(np.gradient(P, axis=0), axis=0) * 400
    ug = np.einsum('nij,nj->ni', Rg, ac) - acc(G); ue = np.einsum('nij,nj->ni', Re, ac) - acc(E)
    B = 100; nb = n // B
    def ang(u):
        m = np.array([u[b * B:(b + 1) * B].mean(0) for b in range(nb)]); m /= np.linalg.norm(m, axis=1, keepdims=True)
        ref = m.mean(0); ref /= np.linalg.norm(ref); return np.degrees(np.arccos(np.clip(m @ ref, -1, 1)))
    print(f'{parts[1][:30]:30s} GT ' + ' '.join(f'{x:4.1f}' for x in ang(ug)) + ' | EST ' + ' '.join(f'{x:4.1f}' for x in ang(ue)))
