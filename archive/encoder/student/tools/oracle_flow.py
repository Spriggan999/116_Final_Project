"""oracle_flow.py DLOG_DIR TLOG_DIR OUT_SIDE_DIR : census of the tracker's start / LK errors against ground truth, and sparse ORACLE
side files for uses (b) and (c).

A window feature is triangulated from all its window observations with the ground-truth poses (as in oracle_depth.py). For every
tracked frame step k-1 -> k of such a feature (ENC_TLOG lines of members 0 and 1), the TRUE position in frame k of the surface
point under the tracker in frame k-1 is the rigid reprojection of the observed pixel at the triangulated depth. This gives
  start error   |tracker's LK start - truth|       (what a perfect flow network could remove: use (c))
  LK error      |LK result - truth| of this step   (what a perfect per-observation sigma / validity would know: use (b))
Side file channels (frame k-1, cell of the previous position): 2,3 true flow; 4 ln LK step error; 5 validity = error < 1 px.
"""
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh"
from oracle_depth import quat_R, FEEDS, MIN_PAR, MAX_REPR_PX
GH, GW = 30, 40


def one(job):
    s, flight, dlog, tlog, out = job
    feed = FEEDS / s / flight; n = int((feed / 'shape.txt').read_text().split()[0]); cfg = json.loads((feed / 'config.json').read_text())
    gt = np.fromfile(feed / 'gt.f64').reshape(n, 7); Rg = quat_R(gt[:, 3:7]); pg = gt[:, :3]
    fx, fy, cx, cy, W, H = cfg['fx'], cfg['fy'], cfg['cx'], cfg['cy'], cfg['width'], cfg['height']
    rows = []; lost = tot = 0
    for m in range(2):
        p = Path(dlog) / s / f'{flight}.dlog.{m}'; q = Path(tlog) / s / f'{flight}.tlog.{m}'
        if not p.exists() or not q.exists(): continue
        o = [l.split() for l in p.read_text().splitlines() if l.startswith('O ')]
        if not o: continue
        a = np.array(o)[:, 1:].astype(np.float64); uid = a[:, 0].astype(np.int64); fr = a[:, 1].astype(np.int64); u, v = a[:, 2], a[:, 3]
        od = np.argsort(uid, kind='stable'); uid, fr, u, v = uid[od], fr[od], u[od], v[od]
        ok = fr < n; uid, fr, u, v = uid[ok], fr[ok], u[ok], v[ok]
        b = np.stack([u, v, np.ones_like(u)], 1); d = np.einsum('nij,nj->ni', Rg[fr], b); d /= np.linalg.norm(d, axis=1, keepdims=True)
        st = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]]); cnt = np.diff(np.r_[st, len(uid)]); gid = np.repeat(np.arange(len(st)), cnt)
        A = np.eye(3)[None] - d[:, :, None] * d[:, None, :]; SA = np.zeros((len(st), 3, 3)); Sb = np.zeros((len(st), 3))
        np.add.at(SA, gid, A); np.add.at(Sb, gid, np.einsum('nij,nj->ni', A, pg[fr]))
        det = np.linalg.det(SA); usable = (cnt >= 3) & (det > 1e-12)
        X = np.zeros((len(st), 3)); X[usable] = np.linalg.solve(SA[usable], Sb[usable][:, :, None])[:, :, 0]
        rel = X[gid] - pg[fr]; pc = np.einsum('nji,nj->ni', Rg[fr], rel); z = pc[:, 2]
        err = np.hypot((pc[:, 0] / np.where(z > 1e-6, z, 1) - u) * fx, (pc[:, 1] / np.where(z > 1e-6, z, 1) - v) * fy)
        ang = np.arccos(np.clip(np.einsum('ni,ni->n', d, d[st][gid]), -1, 1))
        par = np.maximum.reduceat(ang, st); emax = np.maximum.reduceat(err, st); zmin = np.minimum.reduceat(z, st)
        usable &= (par >= MIN_PAR) & (zmin > 0.2); good = usable & (emax <= MAX_REPR_PX)
        uids = uid[st]; nu = int(uids.max()) + 1
        Xu = np.zeros((nu, 3)); us = np.zeros(nu, bool); gd = np.zeros(nu, bool); Xu[uids] = X; us[uids] = usable; gd[uids] = good
        t = np.loadtxt(q, ndmin=2)
        if t.size == 0: continue
        tu = t[:, 0].astype(np.int64); k = t[:, 1].astype(np.int64)
        tot += len(t); lost += int((t[:, 11] == 0).sum())
        sel = (tu < nu) & (k >= 1) & (k < n); sel[sel] &= us[tu[sel]]
        t, tu, k = t[sel], tu[sel], k[sel]
        zc = np.einsum('nji,nj->ni', Rg[k - 1], Xu[tu] - pg[k - 1])[:, 2]
        okz = zc > 0.2; t, tu, k, zc = t[okz], tu[okz], k[okz], zc[okz]
        bp = np.stack([(t[:, 2] - cx) / fx, (t[:, 3] - cy) / fy, np.ones(len(t))], 1) * zc[:, None]
        Xw = np.einsum('nij,nj->ni', Rg[k - 1], bp) + pg[k - 1]
        qc = np.einsum('nji,nj->ni', Rg[k], Xw - pg[k])
        okq = qc[:, 2] > 0.05
        xt = fx * qc[:, 0] / np.where(okq, qc[:, 2], 1) + cx; yt = fy * qc[:, 1] / np.where(okq, qc[:, 2], 1) + cy
        e_lk = np.hypot(t[:, 4] - xt, t[:, 5] - yt); e_st = np.hypot(t[:, 6] - xt, t[:, 7] - yt); e_gy = np.hypot(t[:, 8] - xt, t[:, 9] - yt)
        rows.append(np.stack([k - 1, t[:, 2], t[:, 3], xt - t[:, 2], yt - t[:, 3], e_lk, e_st, e_gy, t[:, 11], gd[tu].astype(float), okq.astype(float)], 1))
    side = np.full((n, GH, GW, 6), np.nan, np.float32)
    stats = None
    if rows:
        R = np.concatenate(rows); R = R[R[:, 10] > 0]
        kk = R[:, 0].astype(np.int64); gx = np.clip((R[:, 1] * GW / W).astype(np.int64), 0, GW - 1); gy = np.clip((R[:, 2] * GH / H).astype(np.int64), 0, GH - 1)
        cell = (kk * GH + gy) * GW + gx; od = np.argsort(cell, kind='stable'); R, cell = R[od], cell[od]
        st = np.flatnonzero(np.r_[True, cell[1:] != cell[:-1]]); en = np.r_[st[1:], len(cell)]
        flat = side.reshape(-1, 6)
        for a0, b0 in zip(st, en):
            r = R[a0:b0]; g = r[r[:, 9] > 0]
            if len(g): flat[cell[a0], 2] = np.median(g[:, 3]); flat[cell[a0], 3] = np.median(g[:, 4])
            tr = r[r[:, 8] > 0]
            if len(tr): e = float(np.median(tr[:, 5])); flat[cell[a0], 4] = np.log(max(e, 0.05)); flat[cell[a0], 5] = 1.0 if e < 1.0 else 0.0
        G = R[R[:, 9] > 0]; Tk = R[R[:, 8] > 0]
        stats = dict(n=len(R), n_good=len(G), st_med=float(np.median(G[:, 6])) if len(G) else np.nan, st_p90=float(np.percentile(G[:, 6], 90)) if len(G) else np.nan,
                     st_gt2=float((G[:, 6] > 2).mean()) if len(G) else np.nan, gy_med=float(np.median(G[:, 7])) if len(G) else np.nan, gy_p90=float(np.percentile(G[:, 7], 90)) if len(G) else np.nan,
                     lk_med=float(np.median(Tk[:, 5])), lk_p90=float(np.percentile(Tk[:, 5], 90)), lk_gt1=float((Tk[:, 5] > 1).mean()),
                     lk_med_good=float(np.median(G[G[:, 8] > 0][:, 5])) if len(G) else np.nan, lost=lost / max(tot, 1))
    Path(out, s).mkdir(parents=True, exist_ok=True)
    with open(Path(out, s, flight + '.bin'), 'wb') as f:
        np.array([0x31434E45, n, GH, GW, 6], np.int32).tofile(f); side.astype(np.float16).tofile(f)
    return s, flight, stats


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('dlog'); ap.add_argument('tlog'); ap.add_argument('out')
    ap.add_argument('--sets', nargs='+', default=['yaw-dev', 's3-dev', 's3-forest-dev', 's3-warehouse-dev', 'r3-v7b-dev', 'real2-dev']); a = ap.parse_args()
    jobs = [(s, d.name, a.dlog, a.tlog, a.out) for s in a.sets for d in sorted((FEEDS / s).iterdir()) if (d / 'frames.g8').exists()]
    with ProcessPoolExecutor(10) as pool: rows = list(pool.map(one, jobs))
    print("set                 flights  steps(usable)  good%   START err px: med / p90 / >2px   gyro-only: med / p90   LK step err px: med / p90 / >1px   (good tracks med)   lost/frame")
    for s in a.sets:
        r = [x[2] for x in rows if x[0] == s and x[2]]
        if not r: continue
        w = np.array([x['n'] for x in r], float); m = lambda k: float(np.nansum([x[k] * x['n'] for x in r]) / w.sum())
        print(f"{s:18s}  {len(r):3d}  {int(w.sum()):10d}   {100 * sum(x['n_good'] for x in r) / w.sum():5.1f}     {m('st_med'):.2f} / {m('st_p90'):.2f} / {100 * m('st_gt2'):.1f} %        {m('gy_med'):.2f} / {m('gy_p90'):.2f}        "
              f"{m('lk_med'):.2f} / {m('lk_p90'):.2f} / {100 * m('lk_gt1'):.1f} %      {m('lk_med_good'):.2f}        {100 * m('lost'):.2f} %")
