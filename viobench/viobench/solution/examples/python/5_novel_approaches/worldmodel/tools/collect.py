"""Real rollouts of the estimator on recorded flights -> per-window transitions for the world model.

Runs a host binary built with WM_LOG=1 (and LEARN_RUNTIME=1) on each flight with a policy weight file and
exploration noise, then joins the estimator's per-window log with the ground truth. One .npz per rollout:

  frame[k]      frame index of window k (the update frame; multipliers a[k] act on frames frame[k] .. frame[k+1]-1)
  x[k, 9]       the estimator's policy features (learned/README.md)
  a[k, 7]       applied log multipliers (policy + exploration, after the cap)
  sig[k, 15]    sqrt diag P (p, v, theta, b_a, b_g) at the window start
  ep, ev, eth   [k, 3] position / velocity / attitude error (estimate - truth) in the gravity-aligned world frame,
                taken at frame[k] - 1 (the output just before the window's update)
  vt[k, 3]      true velocity (world) at frame[k] - 1
  r[k]          mean squared position error over the window's frames (the per-window ATE contribution)
  done[k]       1 if the estimator failed (stopped / non-finite) inside the window
  rmse, frames  whole-flight unaligned position RMSE (== the sandbox metric) and frames completed
  ctx[3]        per-flight context: horizontal FOV / 100 deg, mean true speed (m/s), log measured gyro-noise ratio

    python collect.py --bin BIN --weights W.txt --sets train-hard ... --out DIR --expl 0.3 --seeds 0 1 --workers 6
"""
import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds')


def quat_to_R(q):   # [qx qy qz qw] -> (n, 3, 3)
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = np.sqrt(x * x + y * y + z * z + w * w) + 1e-12
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def rot_log(R):     # (n, 3, 3) -> rotation vectors (n, 3)
    c = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    th = np.arccos(c)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    s = np.where(th < 1e-6, 0.5, th / (2 * np.sin(np.maximum(th, 1e-6))))
    return v * s[:, None]


def parse_log(path):
    I, W = None, []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == 'I':
            I = np.array(p[1:], float)
        elif p[0] == 'W':
            W.append([float(v) for v in p[1:]])
    return I, np.array(W)


def build(feed, est, log):
    I, W = parse_log(log)
    shape = [int(v) for v in (feed / 'shape.txt').read_text().split()]
    nf = shape[0]
    gt = np.fromfile(feed / 'gt.f64').reshape(nf, 7)
    ft = np.fromfile(feed / 'frame_times.f64')
    est = np.fromfile(est).reshape(nf, 13)
    cfg = json.loads((feed / 'config.json').read_text())
    if I is None or len(W) < 3:
        return None
    R_wc0 = I[:9].reshape(3, 3)
    ok = np.isfinite(est).all(1)
    nok = int(np.argmin(ok)) if not ok.all() else nf
    # whole-flight metric (host_run's: missing frames count the truth's distance from the origin)
    d2 = np.where(ok, ((est[:, :3] - gt[:, :3]) ** 2).sum(1), (gt[:, :3] ** 2).sum(1))
    rmse = float(np.sqrt(d2.mean()))
    estf = np.where(ok[:, None], est, 0.0)
    estf[:, 6] = np.where(ok, est[:, 6], 1.0)
    Rg, Re = quat_to_R(gt[:, 3:7]), quat_to_R(estf[:, 3:7])
    dt = np.gradient(ft)
    v_gt = np.gradient(gt[:, :3], axis=0) / dt[:, None]                  # c0 frame
    v_est = np.einsum('nij,nj->ni', Re, estf[:, 7:10])                    # twist (current camera) -> c0
    ep = (estf[:, :3] - gt[:, :3]) @ R_wc0.T
    ev = (v_est - v_gt) @ R_wc0.T
    eth = rot_log(np.einsum('nij,nkj->nik', Re, Rg)) @ R_wc0.T          # R_est R_gt^T, world axes
    vt = v_gt @ R_wc0.T
    frame = np.searchsorted(ft, W[:, 1] - 1e-6)
    frame = np.clip(frame, 1, nf - 1)
    K = len(frame)
    s = frame - 1
    nxt = np.append(frame[1:], nf)
    r = np.array([d2[frame[k]:nxt[k]].mean() for k in range(K)])
    done = np.array([1.0 if frame[k] <= nok < nxt[k] or nok < frame[k] else 0.0 for k in range(K)])
    x = W[:, 2:11]
    fov = 2 * np.degrees(np.arctan(cfg['width'] / (2 * cfg['fx'])))
    ctx = np.array([fov / 100.0, float(np.linalg.norm(vt[:nok], axis=1).mean()), float(np.median(x[:, 8]))])
    return dict(frame=frame, t=W[:, 1], x=x, a=W[:, 11:18], vw=W[:, 18:21], sig=W[:, 24:39],
                ep=ep[s], ev=ev[s], eth=eth[s], vt=vt[s], r=r, done=done, rmse=rmse, frames=nok, ctx=ctx,
                ep_all=ep.astype(np.float32))


def run(binary, wfile, feed, seed, expl, hold, out):
    if out.exists():
        return float(np.load(out)['rmse'])
    with tempfile.TemporaryDirectory(dir='/dev/shm') as td:
        env = dict(os.environ, WM_LFILE=f'{td}/log.txt', WM_EXPL=str(expl), WM_SEED=str(seed), WM_HOLD=str(hold),
                   LEARN_WFILE=str(wfile))
        r = subprocess.run([str(binary), str(feed), f'{td}/est.f64'], capture_output=True, text=True, env=env, timeout=900)
        d = build(feed, f'{td}/est.f64', f'{td}/log.txt')
    if d is None:
        return float('nan')
    host = float(r.stdout.split()[1])
    assert abs(host - d['rmse']) < 1e-3 * max(1, host), (feed, host, d['rmse'])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **d)
    os.replace(tmp, out)
    return d['rmse']


def flights_of(sets, exclude=()):
    fl = []
    for s in sets:
        for d in sorted((FEEDS / s).iterdir()):
            if (d / 'frames.g8').exists() and not any(e in d.name for e in exclude):
                fl.append(d)
    return fl


def collect(binary, wfile, flights, seeds, expl, hold, outdir, workers=6):
    jobs = [(f, s, Path(outdir) / f'{f.parent.name}__{f.name}__s{s}.npz') for f in flights for s in seeds]
    with ThreadPoolExecutor(workers) as pool:
        res = list(pool.map(lambda j: run(binary, wfile, j[0], j[1], expl, hold, j[2]), jobs))
    return np.array(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--sets', nargs='+', required=True)
    ap.add_argument('--exclude', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--expl', type=float, default=0.0)
    ap.add_argument('--hold', type=int, default=4)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    fl = flights_of(a.sets, a.exclude)
    r = collect(a.bin, a.weights, fl, a.seeds, a.expl, a.hold, a.out, a.workers)
    print(f'{len(r)} rollouts, mean rmse {np.nanmean(r):.4f}')


if __name__ == '__main__':
    main()
