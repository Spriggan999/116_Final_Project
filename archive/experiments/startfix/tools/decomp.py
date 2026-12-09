"""decomp.py EST_DIR [filter]: how much error remains if the error at T s is removed (offset) and/or scale fit after T."""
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
    if not np.isfinite(E).all(): continue
    D = E - G; r0 = np.sqrt((D ** 2).sum(1).mean()); row = [r0]
    for T in (3, 6, 10):
        k = T * 20; D2 = D.copy(); D2[k:] -= D[k]; row.append(np.sqrt((D2 ** 2).sum(1).mean()))
    # scale of segment after 6 s, relative motion: fit s on (E-E[k]) vs (G-G[k])
    k = 120; e = E[k:] - E[k]; g = G[k:] - G[k]; s = (e * g).sum() / (e * e).sum(); row.append(s)
    D3 = D.copy(); D3[k:] = (D[k] + s * e - g); row.append(np.sqrt((D3 ** 2).sum(1).mean()))
    out.setdefault(parts[1], []).append(row)
print(f"{'rec':34s} {'n':>3s}  r0     -off3s -off6s -off10s s_after6 r(off6+scale)")
for r, rows in out.items():
    a = np.mean(rows, 0); print(f'{r[:34]:34s} {len(rows):3d} ' + ' '.join(f'{x:6.3f}' for x in a))
