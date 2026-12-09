"""Per-flight motion features from feed ground truth (gt.f64: n x [x y z qx qy qz qw], T_c0_ck at 20 Hz; imu.f64: rows
[t ax ay az gx gy gz], 10 per frame). Writes features.json {set: {flight: {...}}}.
    $PY features.py [SET ...]"""
import json, os, sys
from pathlib import Path
import numpy as np
FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds'); OUT = Path(__file__).resolve().parent / 'features.json'
DEV = ['yaw-dev', 'r3-v7f-dev', 'r3-v8f-dev', 's3-dev', 's3-warehouse-dev', 's3-forest-dev', 'train-hard', 'train-med',
       'normal-dev2', 'real2-dev', 'real-m3ed-dev', 'real-uzh-dev', 'real-euroc-vr-dev']


def qmat(q):
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def smooth(x, k):
    if k <= 1: return x
    ker = np.ones(k) / k
    return np.stack([np.convolve(np.pad(x[:, i], (k // 2, k - 1 - k // 2), mode='edge'), ker, 'valid') for i in range(x.shape[1])], 1)


def feats(feed):
    n = int((feed / 'shape.txt').read_text().split()[0]); dt = 0.05
    g = np.fromfile(feed / 'gt.f64').reshape(n, 7).copy()
    p, q = g[:, :3], g[:, 3:] / np.linalg.norm(g[:, 3:], axis=1, keepdims=True)
    R = qmat(q)                                     # R_c0_ck
    ps = smooth(p, 5)                               # 0.25 s box: removes mocap jitter on real GT, ~nothing on sims
    v = np.gradient(ps, dt, axis=0); sp = np.linalg.norm(v, axis=1)
    a = np.gradient(smooth(v, 5), dt, axis=0); an = np.linalg.norm(a, axis=1)
    # angular rate (body) from consecutive rotations
    dR = np.einsum('nji,njk->nik', R[:-1], R[1:])  # R_k^T R_{k+1}
    ang = np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)) / dt
    w_axis = np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1)
    w_axis /= np.maximum(np.linalg.norm(w_axis, axis=1, keepdims=True), 1e-12)
    wb = w_axis * ang[:, None]                      # body (camera) frame rate
    # gravity "up" in c0 from the IMU: mean specific force rotated into c0 (mean accel ~ 0 over a flight)
    cfg = json.loads((feed / 'config.json').read_text()); Rci = np.array(cfg['T_cam_imu'])[:3, :3]
    imu = np.fromfile(feed / 'imu.f64').reshape(-1, 7)
    m = min(len(imu) // 10, n)
    f_cam = imu[:m * 10, 1:4].reshape(m, 10, 3).mean(1) @ Rci.T
    up = np.einsum('nij,nj->ni', R[:m], f_cam).mean(0); up /= np.linalg.norm(up)
    wc0 = np.einsum('nij,nj->ni', R[:-1], wb)       # rate in c0 frame
    yaw = wc0 @ up
    t_move = float(np.argmax(sp > 0.2) * dt)        # first time the (smoothed) GT speed exceeds 0.2 m/s
    hover = bool(t_move > 3.0)                      # agile no-hover sims start moving at ~1.5-2.6 s, hover sims at 4.5-6.5 s
    return dict(n=n, dur=n * dt, rms_speed=float(np.sqrt(np.mean(sp ** 2))), p90_speed=float(np.percentile(sp, 90)),
                mean_speed=float(sp.mean()), rms_acc=float(np.sqrt(np.mean(an ** 2))), rms_omega=float(np.sqrt(np.mean(ang ** 2))),
                rms_yaw=float(np.sqrt(np.mean(yaw ** 2))), start_hover=hover, t_move=t_move,
                path=float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))),
                extent=float(np.sqrt(np.mean(np.sum((p - p.mean(0)) ** 2, 1)))))


if __name__ == '__main__':
    sets = sys.argv[1:] or DEV
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    for s in sets:
        out[s] = {}
        for f in sorted(d for d in (FEEDS / s).iterdir() if (d / 'gt.f64').exists()):
            try: out[s][f.name] = feats(f)
            except Exception as e: print('FAIL', s, f.name, e)
        r = list(out[s].values())
        print(f"{s:20s} n={len(r):2d} " + "  ".join(f"{k} {np.mean([x[k] for x in r]):.3f}" for k in
              ('rms_speed', 'p90_speed', 'rms_acc', 'rms_omega', 'rms_yaw', 'dur', 'start_hover', 'extent')), flush=True)
    OUT.write_text(json.dumps(out, indent=1))
