"""vdrift.py EST_DIR: vertical error slope (cm/s, + = est above GT) per recording (mean, min, max over starts), and horizontal-scale slope."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
d = Path(sys.argv[1]); out = {}
for f in sorted(d.glob('*.f64')):
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]; skip = int(parts[2][1:]) if len(parts) > 2 else 0
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); G = (gt[skip:, :3] - gt[skip, :3]) @ R[skip]; E = est[skip:, :3]
    if not np.isfinite(E).all() or len(E) < 400: continue
    Rr = np.einsum('ji,njk->nik', R[skip], R[skip:]); idx = np.clip(np.searchsorted(imu[:, 0], ft[skip:]), 0, len(imu) - 1)
    up = np.einsum('nij,jk,nk->ni', Rr, Rci, imu[idx, 1:4]).mean(0); up /= np.linalg.norm(up)
    t = np.arange(len(E)) / 20; dv = (E - G) @ up; k = 120
    sl = np.polyfit(t[k:], dv[k:], 1)[0] * 100
    out.setdefault(parts[1], []).append(sl)
for r, v in out.items(): print(f'{r[:36]:36s} n {len(v):2d} vslope {np.mean(v):6.2f} cm/s  [{np.min(v):6.2f}, {np.max(v):6.2f}]')
