"""diag.py EST_DIR [filter] : per-run error decomposition of kept est .f64 (ev.py EV_KEEP=1) against GT.
For each run: unaligned rmse; rmse after best scale (est*s); after best rotation about gravity (yaw);
after yaw+scale; vertical vs horizontal rmse; error at 5 s / 10 s / end; max jump (est step - gt step);
end heading error; speed ratio est/true; IMU accel hf std (vibration)."""
import sys, json
from pathlib import Path
import numpy as np
FEEDS = {'real2-dev': Path('/tmp/learned-94445/feeds/real2-dev'), 'euroc-mh': Path('/var/tmp/realism-94445/real/feeds/euroc-mh'),
         'm3x': Path('/var/tmp/realism-94445/realfix/feeds/m3x'), 'real2-test': Path('/tmp/learned-94445/feeds/real2-test'), 'longmh': Path('/tmp/ld-94445/longmh')}
class _FD(dict):
    def __missing__(self, k): return Path('/tmp/learned-94445/feeds') / k
FEEDS = _FD(FEEDS)

def q2m(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1), np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
                     np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], -2)

def load(feed):
    n = int((feed / 'shape.txt').read_text().split()[0]); gt = np.fromfile(feed / 'gt.f64').reshape(n, 7)
    imu = np.fromfile(feed / 'imu.f64').reshape(-1, 7); ft = np.fromfile(feed / 'frame_times.f64')
    cfg = json.loads((feed / 'config.json').read_text()); T = np.array(cfg['T_cam_imu']); return n, gt, imu, ft, T[:3, :3], cfg

def rot_axis(a, th):
    a = a / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

def analyse(feed, skip, est):
    n, gt, imu, ft, Rci, cfg = load(feed)
    R = q2m(gt[:, 3:]); P = gt[:, :3]
    R0 = R[skip]; p0 = P[skip]
    G = (P[skip:] - p0) @ R0          # rows: R0^T (p - p0)
    Rr = np.einsum('ji,njk->nik', R0, R[skip:])
    # gravity (up, specific force) in c_skip: mean of R_c0_ck Rci a_k over the run
    idx = np.clip(np.searchsorted(imu[:, 0], ft[skip:]), 0, len(imu) - 1)
    a = imu[idx, 1:4]; up = np.einsum('nij,jk,nk->ni', Rr, Rci, a).mean(0); up /= np.linalg.norm(up)
    E = est[skip:, :3]; ok = np.isfinite(E).all(1); m = len(E)
    if not ok.all(): return None
    t = ft[skip:] - ft[skip]
    def rmse(X): return float(np.sqrt(((X - G) ** 2).sum(1).mean()))
    r0 = rmse(E)
    s = float((E * G).sum() / (E * E).sum()); rs = rmse(E * s)
    best = (1e9, 0)
    for th in np.linspace(-0.6, 0.6, 121):
        Q = rot_axis(up, th); v = rmse(E @ Q.T); best = min(best, (v, th))
    ry, thy = best
    Q = rot_axis(up, thy); EQ = E @ Q.T; s2 = float((EQ * G).sum() / (EQ * EQ).sum()); rys = rmse(EQ * s2)
    D = E - G; dv = D @ up; dh = D - np.outer(dv, up)
    rv = float(np.sqrt((dv ** 2).mean())); rh = float(np.sqrt((dh ** 2).sum(1).mean()))
    def at(sec): k = min(int(sec * 20), m - 1); return float(np.linalg.norm(D[k]))
    st_e = np.diff(E, axis=0); st_g = np.diff(G, axis=0); jump = float(np.linalg.norm(st_e - st_g, axis=1).max())
    # speed ratio over 1 s windows where true speed > 0.3
    k = np.arange(0, m - 20, 10); de = np.linalg.norm(E[k + 20] - E[k], axis=1); dg = np.linalg.norm(G[k + 20] - G[k], axis=1)
    sel = dg > 0.3; sr = float(np.median(de[sel] / dg[sel])) if sel.sum() > 3 else float('nan')
    # heading error at end (yaw part of the rotation error about up)
    Re = q2m(est[skip:, 3:7]); Rerr = Re[-1] @ Rr[-1].T
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rerr) - 1) / 2, -1, 1))))
    # IMU vibration: std of accel minus 10-sample moving average
    ai = imu[(imu[:, 0] >= ft[skip]) & (imu[:, 0] <= ft[-1]), 1:4]
    hf = ai - np.apply_along_axis(lambda c: np.convolve(c, np.ones(10) / 10, 'same'), 0, ai); vib = float(np.linalg.norm(hf[10:-10].std(0)))
    K = 9; Es = np.array([np.convolve(E[:, i], np.ones(K) / K, 'same') for i in range(3)]).T; Es[:K] = E[:K]; Es[-K:] = E[-K:]
    osc = float(np.sqrt(((E - Es) ** 2).sum(1).mean())); rsm = rmse(Es)
    vtrue = float(np.linalg.norm(np.diff(G, axis=0), axis=1).mean() * 20)
    return dict(osc=osc, rsm=rsm, r0=r0, s=s, rs=rs, ry=ry, yaw=float(np.degrees(thy)), rys=rys, s2=s2, rv=rv, rh=rh, e5=at(5), e10=at(10), e30=at(30), eend=at(1e9),
                jump=jump, sr=sr, rot=ang, vib=vib, v=vtrue, dur=m / 20, fx=cfg['fx'])

if __name__ == '__main__':
    d = Path(sys.argv[1]); flt = sys.argv[2] if len(sys.argv) > 2 else ''
    rows = []
    for f in sorted(d.glob('*.f64')):
        if flt not in f.name: continue
        parts = f.stem.split('__'); setn, rec = parts[0], parts[1]; skip = int(parts[2][1:]) if len(parts) > 2 else 0
        feed = FEEDS[setn] / rec; n = int((feed / 'shape.txt').read_text().split()[0])
        est = np.fromfile(f).reshape(n, 13); r = analyse(feed, skip, est)
        if r is None: print('FAIL', f.name); continue
        r['rec'] = rec; r['skip'] = skip; rows.append(r)
    keys = ['r0', 'rsm', 'osc', 'rs', 's', 'ry', 'yaw', 'rys', 'rv', 'rh', 'e5', 'e10', 'e30', 'eend', 'jump', 'sr', 'rot', 'vib', 'v', 'dur']
    print(f"{'rec':34s} {'skip':>4s} " + ' '.join(f'{k:>6s}' for k in keys))
    for r in rows: print(f"{r['rec'][:34]:34s} {r['skip']:4d} " + ' '.join(f'{r[k]:6.2f}' for k in keys))
    print('--- per recording means')
    for rec in sorted(set(r['rec'] for r in rows)):
        rr = [r for r in rows if r['rec'] == rec]; print(f"{rec[:34]:34s} {len(rr):4d} " + ' '.join(f"{np.mean([r[k] for r in rr]):6.2f}" for k in keys))
    json.dump(rows, open(d.parent / (d.name + '_diag.json'), 'w'))
