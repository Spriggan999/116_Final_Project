"""Noise-free motion statistics from ground truth (20 Hz T_c0_ck): kinematic acceleration RMS in 0.2-2 / 2-5 Hz, speed
stats (mean, CV, fraction of time < 0.15 m/s), |omega| and yaw-rate (about the c0 vertical estimated from gravity in the IMU).
    python gtmotion.py SET_OR_FEED_DIR...   (prints per-flight rows and the set median)"""
import sys, json
from pathlib import Path
import numpy as np
FEEDS = Path('/tmp/learned-94445/feeds')
def band(x, lo, hi, fs=20.0):
    X = np.fft.rfft(x - x.mean(0), axis=0); f = np.fft.rfftfreq(len(x), 1 / fs); X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(x), axis=0)
def qR(q):
    x, y, z, w = q.T
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1), np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1),
                     np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], -2)
def stats(d):
    if str(d).endswith('.npz'):
        z = np.load(d, allow_pickle=True); m = z['imu16'].astype(np.float64)
        return stats_arrays(z['gt'].astype(np.float64), np.column_stack([np.zeros(len(m)), m]), json.loads(str(z['cfg'])))
    return stats_arrays(np.fromfile(d / 'gt.f64').reshape(-1, 7), np.fromfile(d / 'imu.f64').reshape(-1, 7), json.loads((d / 'config.json').read_text()))
def stats_arrays(g, imu, cfg):
    n = len(g)
    if n < 200: return None
    p = g[:, :3]; R = qR(g[:, 3:]); dt = 0.05
    # light smoothing (real GT has mocap / LiDAR jitter): 5-tap moving average before differentiation
    k = np.ones(5) / 5; ps = np.stack([np.convolve(p[:, i], k, mode='same') for i in range(3)], 1)
    v = np.gradient(ps, dt, axis=0); a = np.gradient(v, dt, axis=0); sl = slice(10, n - 10)
    sp = np.linalg.norm(v[sl], axis=1)
    alo = np.sqrt((band(a[sl], 0.2, 2.0) ** 2).sum(1).mean()); ahi = np.sqrt((band(a[sl], 2.0, 5.0) ** 2).sum(1).mean())
    # angular velocity from consecutive rotations (camera frame)
    dR = np.einsum('nji,njk->nik', R[:-1], R[1:]); ang = np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)) / dt
    # vertical in c0: mean accelerometer direction (gravity) mapped to c0 via T_cam_imu and R
    Rci = np.array(cfg['T_cam_imu'])[:3, :3]
    am = imu[:len(imu) // 10 * 10, 1:4].reshape(-1, 10, 3).mean(1)[:n]
    up = np.einsum('nij,nj->ni', R[:len(am)], am @ Rci.T).mean(0); up /= np.linalg.norm(up)
    # yaw rate = rotation rate about 'up' (axis-angle vector of dR expressed in c0)
    w = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / 2 / dt   # body rates
    wc0 = np.einsum('nij,nj->ni', R[:-1], w); yaw = np.abs(wc0 @ up)
    return dict(speed=float(sp.mean()), speed_cv=float(sp.std() / max(sp.mean(), 1e-6)), slow_frac=float((sp < 0.15).mean()),
                acc_lo=float(alo), acc_hi=float(ahi), omega=float(np.median(ang)), yaw_rate=float(np.median(yaw)), len_s=n / 20)
K = ['speed', 'speed_cv', 'slow_frac', 'acc_lo', 'acc_hi', 'omega', 'yaw_rate', 'len_s']
if __name__ == '__main__':
    pf = '--pf' in sys.argv
    for s in [a for a in sys.argv[1:] if a != '--pf']:
        d0 = Path(s) if '/' in s else FEEDS / s
        fl = [d0] if (d0 / 'gt.f64').exists() else sorted(x for x in d0.iterdir() if (x / 'gt.f64').exists() or x.suffix == '.npz')
        rows = [(f.name, r) for f in fl if (r := stats(f))]
        if pf:
            for nm, r in rows: print(f'   {nm[-30:]:30s} ' + ' '.join(f'{k}={r[k]:.3g}' for k in K))
        print(f'{s.split("/")[-1]:22s} n={len(rows):2d} ' + ' '.join(f'{k}={np.median([r[k] for _, r in rows]):.3g}' for k in K), flush=True)
