"""vcam.py EST_DIR: velocity direction error in the current camera frame (est twist vs GT), frames with GT speed > 0.5 m/s.
pitch = mean angle in camera y-z plane (+ = est velocity points more toward camera -y = image up), yaw = in x-z plane;
also same using est positions differentiated + est rotation, and the vertical (gravity) elevation bias for reference."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
d = Path(sys.argv[1])
print(f"{'run':30s} pitch_tw  yaw_tw pitch_pos yaw_pos  speedratio")
for f in sorted(d.glob('*.f64')):
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); Rg = np.einsum('ji,njk->nik', R[0], R); Re = diag.q2m(est[:, 3:7])
    G = (gt[:, :3] - gt[0, :3]) @ R[0]; E = est[:, :3]
    vg = np.einsum('nji,nj->ni', Rg, np.gradient(G, axis=0) * 20)          # GT velocity in current camera frame
    ve = est[:, 7:10]; vp = np.einsum('nji,nj->ni', Re, np.gradient(E, axis=0) * 20)
    ok = np.linalg.norm(vg, axis=1) > 0.5
    def ang(v, w):   # pitch (y-z), yaw (x-z) differences
        p = np.degrees(np.arctan2(-v[:, 1], v[:, 2]) - np.arctan2(-w[:, 1], w[:, 2])); y = np.degrees(np.arctan2(v[:, 0], v[:, 2]) - np.arctan2(w[:, 0], w[:, 2]))
        p = (p + 180) % 360 - 180; y = (y + 180) % 360 - 180; fw = (w[:, 2] > 0.5 * np.linalg.norm(w, axis=1))
        return np.median(p[fw]), np.median(y[fw])
    a = ang(ve[ok], vg[ok]); b = ang(vp[ok], vg[ok])
    print(f'{parts[1][:30]:30s} {a[0]:7.2f} {a[1]:7.2f} {b[0]:8.2f} {b[1]:7.2f}  {np.linalg.norm(ve[ok],axis=1).mean()/np.linalg.norm(vg[ok],axis=1).mean():6.3f}')
