"""decomp2.py EST_DIR [filter]: post-6s drift (offset at 6 s removed): rms total / vertical / horizontal; after best yaw (about up, pivot at 6 s);
after best scale; after yaw+scale; error growth (rms in 6-20 s, 20-40, 40+)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
d = Path(sys.argv[1]); flt = sys.argv[2] if len(sys.argv) > 2 else ''
out = {}
for f in sorted(d.glob('*.f64')):
    if flt not in f.name: continue
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]; skip = int(parts[2][1:]) if len(parts) > 2 else 0
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); G = (gt[skip:, :3] - gt[skip, :3]) @ R[skip]; E = est[skip:, :3]
    if not np.isfinite(E).all() or len(E) < 400: continue
    Rr = np.einsum('ji,njk->nik', R[skip], R[skip:]); idx = np.clip(np.searchsorted(imu[:, 0], ft[skip:]), 0, len(imu) - 1)
    up = np.einsum('nij,jk,nk->ni', Rr, Rci, imu[idx, 1:4]).mean(0); up /= np.linalg.norm(up)
    k = 120; e = E[k:] - E[k]; g = G[k:] - G[k]
    rm = lambda x: np.sqrt(((x - g) ** 2).sum(1).mean())
    D = e - g; dv = D @ up; dh = D - np.outer(dv, up)
    best = min((rm(e @ diag.rot_axis(up, th).T), th) for th in np.linspace(-0.4, 0.4, 81))
    s = (e * g).sum() / (e * e).sum(); Q = diag.rot_axis(up, best[1]); eq = e @ Q.T; s2 = (eq * g).sum() / (eq * eq).sum()
    seg = lambda a, b: np.sqrt((D[a:b] ** 2).sum(1).mean()) if b > a else np.nan
    m = len(D); row = [rm(e), np.sqrt((dv ** 2).mean()), np.sqrt((dh ** 2).sum(1).mean()), best[0], np.degrees(best[1]), rm(e * s), s, rm(eq * s2), seg(0, 280), seg(280, 680), seg(680, m)]
    out.setdefault(parts[1], []).append(row)
print(f"{'rec':34s} {'n':>3s} " + ' '.join(f'{h:>6s}' for h in ['drift', 'vert', 'horiz', 'yawfit', 'yawdeg', 'scfit', 's', 'yaw+sc', '6-20s', '20-40', '40+']))
for r, rows in out.items():
    a = np.nanmean(rows, 0); print(f'{r[:34]:34s} {len(rows):3d} ' + ' '.join(f'{x:6.3f}' for x in a))
