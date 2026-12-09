import sys, glob, json, os, numpy as np
from pathlib import Path

def qm(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], -1), np.stack([2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], -1), np.stack([2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], -1)], 1)
def logm(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)); v = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])
    return v * (a / (2 * np.sin(a)) if a > 1e-9 else 0.5)
def expm(r):
    a = np.linalg.norm(r); 
    if a < 1e-12: return np.eye(3)
    k = r / a; K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); return np.eye(3) + np.sin(a)*K + (1-np.cos(a))*K@K
FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')
def up_of(feed, n):
    g = np.fromfile(feed / 'gt.f64').reshape(n, 7); R = qm(g[:, 3:])
    Rci = np.array(json.loads((feed / 'config.json').read_text())['T_cam_imu'])[:3, :3]
    imu = np.fromfile(feed / 'imu.f64').reshape(-1, 7); m = min(len(imu) // 10, n)
    f = imu[:m * 10, 1:4].reshape(m, 10, 3).mean(1) @ Rci.T
    u = np.einsum('nij,nj->ni', R[:m], f).mean(0); return u / np.linalg.norm(u)
rmse = lambda a, b: float(np.sqrt(np.mean(np.sum((a - b) ** 2, 1))))
d = sys.argv[1]
for grp in sys.argv[2:]:
    rows = []
    for f in sorted(glob.glob(f'{d}/{grp}*.npz')):
        z = np.load(f); E = z['est'][:, :3].astype(float); G = z['gt'][:, :3].astype(float)
        s, fl = Path(f).stem.split('__'); up = up_of(FEEDS / s / fl, len(G))
        U, S, Vt = np.linalg.svd(G.T @ E); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ D @ Vt
        rv = logm(R); yaw = rv @ up; tilt = rv - yaw * up
        Ry = expm(yaw * up); Rt = expm(tilt)
        rows.append([rmse(E, G), rmse(E @ R.T, G), rmse(E @ Ry.T, G), rmse(E @ Rt.T, G), abs(np.degrees(yaw)), np.degrees(np.linalg.norm(tilt))])
    r = np.array(rows).mean(0)
    print(f'{grp:24s} n={len(rows):2d} unal {r[0]:.3f} rot {r[1]:.3f} yaw-only {r[2]:.3f} tilt-only {r[3]:.3f}  |yaw| {r[4]:.2f} deg  |tilt| {r[5]:.2f} deg')
