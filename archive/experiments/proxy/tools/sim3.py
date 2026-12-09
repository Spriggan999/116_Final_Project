"""sim3.py DIR: per flight unaligned RMSE vs Sim(3)-aligned RMSE from kept est .f64 (rep.py --keep) and feed GT; prints per-set ratio."""
import sys, json, numpy as np
from pathlib import Path
FD = [Path('/dev/shm/proxy/feeds'), Path('/tmp/learned-94445/feeds')]
def umeyama(X, Y):  # Y ~ s R X + t
    mx, my = X.mean(0), Y.mean(0); Xc, Yc = X - mx, Y - my
    U, S, Vt = np.linalg.svd(Yc.T @ Xc / len(X)); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (Xc ** 2).sum(1).mean(); return s, R, my - s * R @ mx
out = {}
for f in sorted(Path(sys.argv[1]).glob('*.f64')):
    st, fl = f.stem.split('__'); d = next((p / st / fl for p in FD if (p / st / fl).exists()), None)
    if d is None: continue
    n = int((d / 'shape.txt').read_text().split()[0]); g = np.fromfile(d / 'gt.f64').reshape(n, 7)[:, :3]; e = np.fromfile(f).reshape(-1, 13)[:n, :3]
    if not np.isfinite(e).all(): continue
    G = g - g[0]; un = np.sqrt(((e - G) ** 2).sum(1).mean()); s, R, t = umeyama(e, G); al = np.sqrt((((s * (R @ e.T)).T + t - G) ** 2).sum(1).mean())
    out.setdefault(st, []).append((un, al, s))
for st, v in sorted(out.items()):
    v = np.array(v); print(f'{st:20s} n={len(v):3d} unaligned {v[:,0].mean():.3f} sim3 {v[:,1].mean():.3f} ratio {v[:,0].mean()/v[:,1].mean():.2f}  scale {np.exp(np.log(v[:,2]).mean()):.3f} (sd {np.log(v[:,2]).std():.3f})')
