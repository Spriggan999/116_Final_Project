"""longan.py EST_DIR [filter]: long-flight drift decomposition per run (start 0 or skip).
cols: unal, se3 (best rigid fit), sim3, vert rms, horiz rms, dv@30/60/90/end (m, + = est above GT), quad (fraction of vertical
error explained by t^2 vs t: 1=quadratic), rot err end deg (tilt / yaw part), vel-elev bias deg (mean (elev_est - elev_gt) of
c0-frame velocity when speed>0.5), speed ratio, path length."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
def umeyama(E, G, scale):
    me, mg = E.mean(0), G.mean(0); e, g = E - me, G - mg; U, S, Vt = np.linalg.svd(g.T @ e / len(E)); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = (S * np.diag(D)).sum() / (e ** 2).sum(1).mean() if scale else 1.0
    return np.sqrt(((s * e @ R.T - g) ** 2).sum(1).mean())
d = Path(sys.argv[1]); flt = sys.argv[2] if len(sys.argv) > 2 else ''; rows = {}
hdr = ['unal', 'se3', 'sim3', 'vert', 'horiz', 'dv30', 'dv60', 'dv90', 'dvend', 'quad', 'tilt', 'yaw', 'elev', 'spd', 'path']
for f in sorted(d.glob('*.f64')):
    if flt not in f.name: continue
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]; skip = int(parts[2][1:]) if len(parts) > 2 else 0
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); G = (gt[skip:, :3] - gt[skip, :3]) @ R[skip]; E = est[skip:, :3]
    if not np.isfinite(E).all(): continue
    Rg = np.einsum('ji,njk->nik', R[skip], R[skip:]); Re = diag.q2m(est[skip:, 3:7])
    idx = np.clip(np.searchsorted(imu[:, 0], ft[skip:]), 0, len(imu) - 1)
    up = np.einsum('nij,jk,nk->ni', Rg, Rci, imu[idx, 1:4]).mean(0); up /= np.linalg.norm(up)
    t = np.arange(len(E)) / 20; D = E - G; dv = D @ up; dh = D - np.outer(dv, up)
    m = len(E); at = lambda s: dv[min(m - 1, int(s * 20))]
    # quadratic vs linear: fit dv = a t + b t^2
    A = np.column_stack([t, t * t]); c = np.linalg.lstsq(A, dv, rcond=None)[0]; quad = abs(c[1] * t[-1] ** 2) / (abs(c[0] * t[-1]) + abs(c[1] * t[-1] ** 2) + 1e-9)
    # rotation error at end: tilt = angle between est and gt up in camera frame; yaw = remainder about up
    Rerr = Rg[-1] @ Re[-1].T   # maps est-c0... (gt R) (est R)^T, in c0 frame
    ang = np.degrees(np.arccos(np.clip((np.trace(Rerr) - 1) / 2, -1, 1)))
    ue = Re[-1].T @ up; ug = Rg[-1].T @ up; tilt = np.degrees(np.arccos(np.clip(ue @ ug, -1, 1))); yaw = np.sqrt(max(0, ang ** 2 - tilt ** 2))
    vg = np.gradient(G, axis=0) * 20; ve = np.gradient(E, axis=0) * 20
    el = lambda v: np.degrees(np.arcsin(np.clip((v @ up) / (np.linalg.norm(v, axis=1) + 1e-9), -1, 1)))
    ok = np.linalg.norm(vg, axis=1) > 0.5; elev = (el(ve) - el(vg))[ok].mean() if ok.any() else np.nan
    spd = np.linalg.norm(ve[ok], axis=1).mean() / np.linalg.norm(vg[ok], axis=1).mean() if ok.any() else np.nan
    path = np.linalg.norm(np.diff(G, axis=0), axis=1).sum()
    row = [np.sqrt((D ** 2).sum(1).mean()), umeyama(E, G, False), umeyama(E, G, True), np.sqrt((dv ** 2).mean()), np.sqrt((dh ** 2).sum(1).mean()),
           at(30), at(60), at(90), dv[-1], quad, tilt, yaw, elev, spd, path]
    rows[parts[1] + (f'_s{skip}' if skip else '')] = row
print(f"{'run':34s} " + ' '.join(f'{h:>6s}' for h in hdr))
for r, v in rows.items(): print(f'{r[:34]:34s} ' + ' '.join(f'{x:6.2f}' for x in v))
a = np.array(list(rows.values())); print(f"{'MEAN':34s} " + ' '.join(f'{x:6.2f}' for x in a.mean(0)))
