"""gyro_gt.py FEED... : time offset between GT camera rotation and gyro (rotated into camera axes), by cross-correlation."""
import sys, json, numpy as np
def q2m(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def logm(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1); th = np.arccos(c)
    v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / 2
    return v * (th / np.sin(th) if th > 1e-9 else 1)
for d in sys.argv[1:]:
    cfg = json.load(open(d + '/config.json')); T = np.array(cfg['T_cam_imu']); Rci = T[:3, :3]
    ft = np.fromfile(d + '/frame_times.f64'); gt = np.fromfile(d + '/gt.f64').reshape(-1, 7); imu = np.fromfile(d + '/imu.f64').reshape(-1, 7)
    R = [q2m(g[3:7]) for g in gt]
    # camera angular velocity (camera axes) between frames, at mid time
    wc = np.array([logm(R[k].T @ R[k+1]) / (ft[k+1]-ft[k]) for k in range(len(R)-1)]); tm = 0.5 * (ft[1:] + ft[:-1])
    wg = imu[:, 4:7] @ Rci.T; ti = imu[:, 0]
    best = []
    for s in np.arange(-0.06, 0.0601, 0.0025):
        # gyro averaged over [t_k + s, t_{k+1} + s]
        cs = np.concatenate([[np.zeros(3)], np.cumsum(wg[1:] * np.diff(ti)[:, None], 0)])
        def integ(t): return np.stack([np.interp(t, ti, cs[:, i]) for i in range(3)], 1)
        wa = (integ(ft[1:] + s) - integ(ft[:-1] + s)) / np.diff(ft)[:, None]
        e = wa - wc; e -= np.median(e, 0)   # remove bias
        best.append((np.mean(np.sum(e**2, 1)), s))
    best.sort(); print(f'{d.split("/")[-2]:20s} {d.split("/")[-1]:34s} best shift {best[0][1]*1000:+6.1f} ms  rms {np.sqrt(best[0][0]):.4f}  at 0: {np.sqrt([b for b in best if abs(b[1])<1e-9][0][0]):.4f}')
