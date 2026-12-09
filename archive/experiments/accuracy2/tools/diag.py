"""Per-flight error diagnosis: diag.py BIN FEED [FEED...] [--skip N]
Runs BIN on each feed (est cached in realfix/est/<binhash>/), prints unaligned RMSE and its decomposition:
  scale-only fit, yaw-only (rotation about gravity) fit, Sim3; heading error over time; local speed ratio; error at 25/50/75/100 %.
Gravity direction in c0 frame comes from the first IMU samples (mean accel, rotated to camera)."""
import sys, os, json, hashlib, subprocess, argparse
from pathlib import Path
import numpy as np

R = Path('/var/tmp/realism-94445/accuracy2')


def qmat(q):
    x, y, z, w = q.T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def run(b, feed, skip=0):
    h = hashlib.sha1(Path(b).read_bytes()).hexdigest()[:12]
    d = R / 'est' / h; d.mkdir(parents=True, exist_ok=True)
    tag = f'{Path(feed).parent.name}__{Path(feed).name}' + (f'__s{skip}' if skip else '')
    ef = d / f'{tag}.f64'; jf = d / f'{tag}.json'
    if not jf.exists():
        env = dict(os.environ); env['VR_SKIP'] = str(skip)
        r = subprocess.run([b, str(feed), str(ef)], capture_output=True, text=True, env=env, timeout=3600)
        p = r.stdout.split()
        try: un = float(p[p.index('rmse') + 1])
        except Exception: un = float('nan')
        jf.write_text(json.dumps(dict(unaligned=un)))
    return json.loads(jf.read_text())['unaligned'], ef


def fit_rot(E, G, axis=None):
    """best rotation (about axis if given) minimizing |R E - G| (no translation; both start at origin-ish)."""
    if axis is None:
        U, S, Vt = np.linalg.svd(G.T @ E); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); return U @ D @ Vt
    a = axis / np.linalg.norm(axis)
    Ep = E - np.outer(E @ a, a); Gp = G - np.outer(G @ a, a)
    s = np.sum(np.cross(Ep, Gp) @ a); c = np.sum(Ep * Gp); th = np.arctan2(s, c)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def analyse(feed, est_file, skip=0):
    feed = Path(feed); n = int((feed / 'shape.txt').read_text().split()[0])
    cfg = json.loads((feed / 'config.json').read_text()); T = np.array(cfg['T_cam_imu']); Rci = T[:3, :3]
    gt = np.fromfile(feed / 'gt.f64').reshape(n, 7); est = np.fromfile(est_file).reshape(n, -1)
    imu = np.fromfile(feed / 'imu.f64').reshape(-1, 7); ft = np.fromfile(feed / 'frame_times.f64')
    k0 = skip
    gt = gt[k0:].copy(); est = est[k0:]; ft = ft[k0:]
    if k0 > 0:
        R0 = qmat(gt[:1, 3:])[0]; p0 = gt[0, :3].copy(); Rk = qmat(gt[:, 3:])
        gt[:, :3] = (gt[:, :3] - p0) @ R0; Rn = np.einsum('ji,njk->nik', R0, Rk)
        from scipy.spatial.transform import Rotation as Ro
        gt[:, 3:] = Ro.from_matrix(Rn).as_quat()
    ok = np.isfinite(est[:, 0]); m = ok.sum()
    P, G = est[ok, :3], gt[ok, :3]
    # gt relative to first evaluated frame? host compares raw; replicate host: raw gt vs est
    un = np.sqrt(np.mean(np.sum((P - G) ** 2, 1)))
    # gravity in c0 (camera at the first evaluated frame) ~ mean accel over first 0.5 s, rotated to camera
    i0 = np.searchsorted(imu[:, 0], ft[0]); acc = imu[i0:i0 + 100, 1:4].mean(0)
    # when gt is relative to the flight's first frame (skip>0), gt[0] != identity: express gravity in the gt world frame
    Rg0 = qmat(gt[:1, 3:])[0]
    gw = Rg0 @ (Rci @ acc); gw /= np.linalg.norm(gw)
    # decompositions
    s = np.sum(P * G) / max(np.sum(P * P), 1e-12)
    sc = np.sqrt(np.mean(np.sum((s * P - G) ** 2, 1)))
    Ry = fit_rot(P, G, gw); yw = np.sqrt(np.mean(np.sum((P @ Ry.T - G) ** 2, 1)))
    yaw_fit = np.degrees(np.arctan2(Ry[1, 0], Ry[0, 0]))
    ang = np.degrees(np.arccos(np.clip((np.trace(Ry) - 1) / 2, -1, 1)))
    # scale + yaw
    Py = P @ Ry.T; s2 = np.sum(Py * G) / max(np.sum(Py * Py), 1e-12); sy = np.sqrt(np.mean(np.sum((s2 * Py - G) ** 2, 1)))
    # orientation error over time: R_err = R_est R_gt^T in world; heading part = rotation about gw
    Re = qmat(est[ok, 3:7]); Rg = qmat(gt[ok, 3:7]); Rerr = Re @ np.transpose(Rg, (0, 2, 1))
    tot = np.degrees(np.arccos(np.clip((np.trace(Rerr, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    w = np.stack([Rerr[:, 2, 1] - Rerr[:, 1, 2], Rerr[:, 0, 2] - Rerr[:, 2, 0], Rerr[:, 1, 0] - Rerr[:, 0, 1]], 1) / 2
    hd = np.degrees(np.arcsin(np.clip(w @ gw, -1, 1)))
    # local speed ratio over 2 s windows
    W = 40; dE = np.linalg.norm(P[W:] - P[:-W], axis=1); dG = np.linalg.norm(G[W:] - G[:-W], axis=1)
    sel = dG > 0.3; ratio = np.median(dE[sel] / dG[sel]) if sel.any() else np.nan
    q = [int(m * f) - 1 for f in (0.1, 0.25, 0.5, 0.75, 1.0)]
    err = np.linalg.norm(P - G, axis=1)
    path = np.sum(np.linalg.norm(np.diff(G, axis=0), axis=1))
    v0 = np.linalg.norm(G[min(10, m - 1)] - G[0]) / max(ft[min(10, m - 1)] - ft[0], 1e-3)
    return dict(n=int(m), unal=un, scale_fit=s, scale_only=sc, yaw_only=yw, yaw_fit_deg=ang, scale_yaw=sy,
                head_err_end=hd[-1], head_err_max=np.abs(hd).max(), rot_err_end=tot[-1], speed_ratio=ratio,
                err_q=[err[i] for i in q], path=path, v0=v0)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('bin'); ap.add_argument('feeds', nargs='+'); ap.add_argument('--skip', type=int, default=0)
    a = ap.parse_args()
    print(f'{"flight":40s} {"unal":>6s} {"s_fit":>5s} {"sOnly":>6s} {"yOnly":>6s} {"yawD":>5s} {"s+y":>6s} {"hdEnd":>6s} {"hdMax":>5s} {"rotE":>5s} {"lspd":>5s}  err@10/25/50/75/100%       path  v0')
    for f in a.feeds:
        un, ef = run(a.bin, f, a.skip)
        d = analyse(f, ef, a.skip)
        print(f'{Path(f).name[:40]:40s} {d["unal"]:6.3f} {d["scale_fit"]:5.2f} {d["scale_only"]:6.3f} {d["yaw_only"]:6.3f} {d["yaw_fit_deg"]:5.1f} {d["scale_yaw"]:6.3f} '
              f'{d["head_err_end"]:6.1f} {d["head_err_max"]:5.1f} {d["rot_err_end"]:5.1f} {d["speed_ratio"]:5.2f}  ' + ' '.join(f'{e:5.2f}' for e in d['err_q']) + f'  {d["path"]:5.0f} {d["v0"]:4.2f}')
