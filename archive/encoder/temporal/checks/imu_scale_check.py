"""metric scale of feed GT positions vs the accelerometer (independent of images and of renderer depth).
Per flight: windows of T s; dv_gt = v(t+T) - v(t) from GT positions (central differences, c0 frame); dv_imu = int R_c0_imu f dt.
Fit dv_imu = s^-1 ... i.e. dv_gt = s * (dv_imu + g T) with unknown constant gravity g (c0 frame): least squares for s, g.
s = 1 means GT positions are metric-consistent with the IMU. python temporal/checks/imu_scale_check.py FEED_ROOT [...]"""
import sys, os, json
sys.path[:0] = ['/var/tmp/realism-94445/enc/temporal', '/var/tmp/realism-94445/enc']
import numpy as np
import tdata


def check(path, T=0.5):
    f = tdata.Flight(path, 'x')
    imu = np.fromfile(os.path.join(path, 'imu.f64')).reshape(-1, 7)
    Rci = np.array(f.cfg['T_cam_imu'], np.float64)[:3, :3]
    t, p = f.t, f.p
    v = np.gradient(p, t, axis=0)
    ti = imu[:, 0]
    # attitude at IMU times: nearest frame (R_c0_ck), imu -> cam: Rci
    fi = np.clip(np.searchsorted(t, ti) - 1, 0, f.n - 1)
    a_c0 = np.einsum('nij,nj->ni', f.R[fi], imu[:, 1:4] @ Rci.T)
    dt = np.diff(ti, prepend=ti[0])
    cum = np.cumsum(a_c0 * dt[:, None], 0)
    rows, rhs = [], []
    step = max(1, int(round(T / np.median(np.diff(t)))))
    for k in range(2, f.n - step - 2, max(1, step // 2)):
        a, b = t[k], t[k + step]
        ia, ib = np.searchsorted(ti, a), np.searchsorted(ti, b)
        if ib >= len(ti):
            break
        dvi = cum[ib] - cum[ia]
        dvg = v[k + step] - v[k]
        # dv_gt = s*dvi + (T)*c  with c = s*g -> unknowns s (1) and c (3)
        for j in range(3):
            r = np.zeros(4); r[0] = dvi[j]; r[1 + j] = b - a
            rows.append(r); rhs.append(dvg[j])
    A, y = np.array(rows), np.array(rhs)
    x, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ x
    s = x[0]; g = np.linalg.norm(x[1:]) / max(abs(s), 1e-9)
    # time-offset scan: shift GT velocity by d frames
    return {'s': round(float(s), 3), 'g_norm': round(float(g), 2), 'res_rms': round(float(np.sqrt(np.mean(res ** 2))), 3),
            'dv_rms': round(float(np.sqrt(np.mean(y ** 2))), 3), 'speed_med': round(float(np.median(np.linalg.norm(v, axis=1))), 2),
            'n': int(f.n)}


if __name__ == '__main__':
    for root in sys.argv[1:]:
        fls = [root] if os.path.exists(os.path.join(root, 'gt.f64')) else [os.path.join(root, d) for d in sorted(os.listdir(root)) if os.path.exists(os.path.join(root, d, 'gt.f64'))]
        for fl in fls[:4]:
            print(os.path.basename(root), os.path.basename(fl), check(fl), flush=True)
