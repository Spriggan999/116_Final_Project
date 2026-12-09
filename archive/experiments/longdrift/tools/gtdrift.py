"""gtdrift.py EST_DIR: test whether the vertical est-GT error is explained by GT tilt drift.
u(t) = GT-apparent gravity direction in c0 (GT rotation x specific force minus GT accel, 10 s smoothing). If the GT frame tilts,
GT velocities pick up a spurious vertical part: pred(t) = -int v_G . (u(t) - u0) dt. Report: GT up drift (deg, start->end),
regression coef b of dv_actual on pred, R^2, rms dv before/after removing b*pred, and same for the EST rotation (should be flat)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
d = Path(sys.argv[1])
def smooth(x, w=200):
    k = np.ones(w) / w; return np.stack([np.convolve(np.pad(x[:, i], (w // 2, w - w // 2 - 1), mode='edge'), k, 'valid') for i in range(3)], 1)
print(f"{'run':30s} gtdrift estdrift  coef    R2  dv_rms  after")
for f in sorted(d.glob('*.f64')):
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); Rg = np.einsum('ji,njk->nik', R[0], R); Re = diag.q2m(est[:, 3:7])
    idx = np.searchsorted(imu[:, 0], ft); a = np.array([imu[max(0, i - 10):max(1, i), 1:4].mean(0) for i in idx]); ac = a @ Rci.T
    G = (gt[:, :3] - gt[0, :3]) @ R[0]; E = est[:, :3]
    acc = lambda P: np.gradient(np.gradient(P, axis=0), axis=0) * 400
    def updir(Rr, P):
        u = smooth(np.einsum('nij,nj->ni', Rr, ac) - acc(P)); return u / np.linalg.norm(u, axis=1, keepdims=True)
    ug = updir(Rg, G); ue = updir(Re, G); u0 = ug[:200].mean(0); u0 /= np.linalg.norm(u0)
    dr = lambda u: np.degrees(np.arccos(np.clip(u[-200:].mean(0) / np.linalg.norm(u[-200:].mean(0)) @ (u[:200].mean(0) / np.linalg.norm(u[:200].mean(0))), -1, 1)))
    vG = np.gradient(G, axis=0) * 20
    pred = -np.cumsum((vG * (ug - u0)).sum(1)) / 20
    dv = (E - G) @ u0
    b = (pred @ dv) / (pred @ pred + 1e-12); r2 = 1 - ((dv - b * pred) ** 2).sum() / ((dv - dv.mean()) ** 2).sum()
    print(f'{parts[1][:30]:30s} {dr(ug):6.2f} {dr(ue):8.2f} {b:6.2f} {r2:5.2f} {np.sqrt((dv**2).mean()):6.2f} {np.sqrt(((dv - b*pred)**2).mean()):6.2f}  (unit-coef after {np.sqrt(((dv - pred)**2).mean()):5.2f})')
