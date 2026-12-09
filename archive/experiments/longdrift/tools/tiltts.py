"""tiltts.py EST_DIR: output-orientation error over time per run: tilt (deg, vs GT gravity) and yaw part, at 1,5,10,30,60,90,end s."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
d = Path(sys.argv[1]); T = [1, 5, 10, 20, 30, 60, 90, 119]
print(f"{'run':34s} " + ' '.join(f't{x:>4d}' for x in T) + '   |  yaw ' + ' '.join(f'{x:>5d}' for x in T))
for f in sorted(d.glob('*.f64')):
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]; skip = int(parts[2][1:]) if len(parts) > 2 else 0
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); Rg = np.einsum('ji,njk->nik', R[skip], R[skip:]); Re = diag.q2m(est[skip:, 3:7])
    idx = np.clip(np.searchsorted(imu[:, 0], ft[skip:]), 0, len(imu) - 1)
    up = np.einsum('nij,jk,nk->ni', Rg, Rci, imu[idx, 1:4]).mean(0); up /= np.linalg.norm(up)
    tl, yw = [], []
    for s in T:
        k = min(len(Re) - 1, s * 20); ue = Re[k].T @ up; ug = Rg[k].T @ up
        # signed tilt components in GT camera frame not needed; magnitude
        tilt = np.degrees(np.arccos(np.clip(ue @ ug, -1, 1))); E = Rg[k] @ Re[k].T
        ang = np.degrees(np.arccos(np.clip((np.trace(E) - 1) / 2, -1, 1))); tl.append(tilt); yw.append(np.sqrt(max(0, ang * ang - tilt * tilt)))
    print(f'{parts[1][:34]:34s} ' + ' '.join(f'{x:5.2f}' for x in tl) + '   |      ' + ' '.join(f'{x:5.2f}' for x in yw))
