"""oracle_depth.py DLOG_DIR OUT_SIDE_DIR [--sets ...] : sparse ORACLE depth side files from a logged reference run.

Pass 1 (evalenc.py run ... --dlog DIR) logs every window observation of every ensemble member: "O uid frame u v" (normalised
image coordinates). Here each feature is triangulated from ALL observations of its life with the GROUND-TRUTH camera poses
(gt.f64, T_c0_ck), which gives its true depth in every frame where it was seen (as far as its track is accurate). Features with
too little parallax or a poor fit get no value. The depths are rasterised per frame into a coarse grid (cell median of ln z) in
the side-file format read by vins_enc/host_run_enc.cpp. This is an upper bound for a per-feature depth prior at corner positions.
"""
import argparse, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh"
import json
FEEDS = Path(f'/tmp/learned-{os.getuid()}/feeds'); GH, GW = 30, 40
MIN_PAR = np.radians(float(os.environ.get("ORACLE_PAR_DEG", "2.0"))); MAX_REPR_PX = float(os.environ.get("ORACLE_REPR", "1.5")); SIG_PX = 0.5


def quat_R(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def one(job):
    s, flight, dlog, out = job
    feed = FEEDS / s / flight; n = int((feed / 'shape.txt').read_text().split()[0]); cfg = json.loads((feed / 'config.json').read_text())
    gt = np.fromfile(feed / 'gt.f64').reshape(n, 7); Rg = quat_R(gt[:, 3:7]); pg = gt[:, :3]
    fx, fy, cx, cy, W, H = cfg['fx'], cfg['fy'], cfg['cx'], cfg['cy'], cfg['width'], cfg['height']
    pts = []; n_feat = n_ok = 0
    for m in range(5):
        p = Path(dlog) / s / f'{flight}.dlog.{m}'
        if not p.exists(): continue
        rows = [l.split() for l in p.read_text().splitlines() if l.startswith('O ')]
        if not rows: continue
        a = np.array(rows)[:, 1:].astype(np.float64); uid = a[:, 0].astype(np.int64); fr = a[:, 1].astype(np.int64); u, v = a[:, 2], a[:, 3]
        o = np.argsort(uid, kind='stable'); uid, fr, u, v = uid[o], fr[o], u[o], v[o]
        ok = fr < n; uid, fr, u, v = uid[ok], fr[ok], u[ok], v[ok]
        b = np.stack([u, v, np.ones_like(u)], 1); d = np.einsum('nij,nj->ni', Rg[fr], b); d /= np.linalg.norm(d, axis=1, keepdims=True)
        st = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]]); cnt = np.diff(np.r_[st, len(uid)]); gid = np.repeat(np.arange(len(st)), cnt)
        A = np.eye(3)[None] - d[:, :, None] * d[:, None, :]; SA = np.zeros((len(st), 3, 3)); Sb = np.zeros((len(st), 3))
        np.add.at(SA, gid, A); np.add.at(Sb, gid, np.einsum('nij,nj->ni', A, pg[fr]))
        det = np.linalg.det(SA); good = (cnt >= 3) & (det > 1e-12)
        X = np.zeros((len(st), 3)); X[good] = np.linalg.solve(SA[good], Sb[good][:, :, None])[:, :, 0]
        rel = X[gid] - pg[fr]; pc = np.einsum('nji,nj->ni', Rg[fr], rel)          # point in each observing camera
        z = pc[:, 2]; ex = (pc[:, 0] / np.where(z > 1e-6, z, 1) - u) * fx; ey = (pc[:, 1] / np.where(z > 1e-6, z, 1) - v) * fy
        err = np.hypot(ex, ey); ang = np.arccos(np.clip(np.einsum('ni,ni->n', d, d[st][gid]), -1, 1))
        par = np.maximum.reduceat(ang, st); emax = np.maximum.reduceat(err, st); zmin = np.minimum.reduceat(z, st)
        good &= (par >= MIN_PAR) & (emax <= MAX_REPR_PX) & (zmin > 0.2)
        n_feat += len(st); n_ok += int(good.sum())
        g = good[gid]
        sig = np.clip(SIG_PX / fx / np.maximum(par[gid], 1e-3) * np.sqrt(2), 0.03, 1.0)
        pts.append(np.stack([fr[g], u[g] * fx + cx, v[g] * fy + cy, np.log(z[g]), np.log(sig[g])], 1))
    side = np.full((n, GH, GW, 2), np.nan, np.float32); cover = 0.0
    if pts:
        P = np.concatenate(pts); k = P[:, 0].astype(np.int64); gx = np.clip((P[:, 1] * GW / W).astype(np.int64), 0, GW - 1); gy = np.clip((P[:, 2] * GH / H).astype(np.int64), 0, GH - 1)
        cell = (k * GH + gy) * GW + gx; o = np.argsort(cell, kind='stable'); cell, lz, ls = cell[o], P[o, 3], P[o, 4]
        st = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]]); en = np.r_[st[1:], len(cell)]
        flat = side.reshape(-1, 2)
        for a0, b0 in zip(st, en):
            flat[cell[a0], 0] = np.median(lz[a0:b0]); flat[cell[a0], 1] = np.median(ls[a0:b0])
    Path(out, s).mkdir(parents=True, exist_ok=True)
    with open(Path(out, s, flight + '.bin'), 'wb') as f:
        np.array([0x31434E45, n, GH, GW, 2], np.int32).tofile(f); side.astype(np.float16).tofile(f)
    return s, flight, n_feat, n_ok, float(np.isfinite(side[..., 0]).mean())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dlog'); ap.add_argument('out'); ap.add_argument('--sets', nargs='+', default=['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 'train-hard', 'yaw-dev', 'real2-dev'])
    a = ap.parse_args()
    jobs = [(s, d.name, a.dlog, a.out) for s in a.sets for d in sorted((FEEDS / s).iterdir()) if (d / 'frames.g8').exists()]
    with ProcessPoolExecutor(12) as pool: rows = list(pool.map(one, jobs))
    for s in a.sets:
        r = [x for x in rows if x[0] == s]
        print(f"{s:18s} flights {len(r):2d}  features {sum(x[2] for x in r):8d}  with oracle depth {100 * sum(x[3] for x in r) / max(1, sum(x[2] for x in r)):5.1f} %  grid cells filled {100 * np.mean([x[4] for x in r]):.2f} %")
