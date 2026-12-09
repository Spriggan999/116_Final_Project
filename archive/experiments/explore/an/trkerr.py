"""trkerr.py SET... : tracking error vs track age from pass-1 dlog (member 0), GT-pose triangulation of each feature (>=4 obs, parallax>=1 deg).
Residual = reprojection of the GT-triangulated point vs tracked position (px). Also: fraction of features with max residual > 1.5 px (gross)."""
import sys, json, numpy as np
from pathlib import Path
FE = Path('/tmp/learned-94445/feeds'); DL = Path('/tmp/ex-94445/dl')
def quat_R(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w), 2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w), 2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)], 1).reshape(-1, 3, 3)
for s in sys.argv[1:]:
    AG = []; RE = []; EX = []; EY = []; SC = []; RO = []; gross = 0; nf = 0; meds = []
    for fl in sorted((FE / s).iterdir())[:12]:
        p = DL / s / f'{fl.name}.dlog.0'
        if not p.exists(): continue
        n = int((fl / 'shape.txt').read_text().split()[0]); cfg = json.loads((fl / 'config.json').read_text()); fx = cfg['fx']
        gt = np.fromfile(fl / 'gt.f64').reshape(n, 7); Rg = quat_R(gt[:, 3:]); pg = gt[:, :3]
        rows = [l.split()[1:] for l in p.read_text().splitlines() if l.startswith('O ')]
        a = np.array(rows, float); uid = a[:, 0].astype(int); fr = a[:, 1].astype(int); u, v = a[:, 2], a[:, 3]
        o = np.argsort(uid, kind='stable'); uid, fr, u, v = uid[o], fr[o], u[o], v[o]; ok = fr < n; uid, fr, u, v = uid[ok], fr[ok], u[ok], v[ok]
        b = np.stack([u, v, np.ones_like(u)], 1); d = np.einsum('nij,nj->ni', Rg[fr], b); d /= np.linalg.norm(d, axis=1, keepdims=True)
        st = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]]); cnt = np.diff(np.r_[st, len(uid)]); gid = np.repeat(np.arange(len(st)), cnt)
        A = np.eye(3)[None] - d[:, :, None] * d[:, None, :]; SA = np.zeros((len(st), 3, 3)); Sb = np.zeros((len(st), 3))
        np.add.at(SA, gid, A); np.add.at(Sb, gid, np.einsum('nij,nj->ni', A, pg[fr]))
        good = (cnt >= 4) & (np.linalg.det(SA) > 1e-12)
        X = np.zeros((len(st), 3)); X[good] = np.linalg.solve(SA[good], Sb[good][:, :, None])[:, :, 0]
        pc = np.einsum('nji,nj->ni', Rg[fr], X[gid] - pg[fr]); z = pc[:, 2]
        ex = (pc[:, 0] / np.where(z > 1e-6, z, 1) - u) * fx; ey = (pc[:, 1] / np.where(z > 1e-6, z, 1) - v) * fx; err = np.hypot(ex, ey)
        ang = np.arccos(np.clip(np.einsum('ni,ni->n', d, d[st][gid]), -1, 1)); par = np.maximum.reduceat(ang, st); zmin = np.minimum.reduceat(z, st)
        good &= (par >= np.radians(1)) & (zmin > 0.2)
        emax = np.maximum.reduceat(err, st); nf += good.sum(); gross += (good & (emax > 1.5)).sum()
        g = good[gid] & (np.repeat(emax, cnt) <= 5)
        f0 = np.repeat(fr[st], cnt); z0 = np.repeat(z[st], cnt)
        Rr = np.einsum('nji,njk->nik', Rg[f0], Rg[fr]); roll = np.arctan2(Rr[:, 1, 0] - Rr[:, 0, 1], Rr[:, 0, 0] + Rr[:, 1, 1])
        SC.append(np.abs(np.log(np.where(z > 0.2, z0 / np.where(z > 0.2, z, 1), 1)))[g]); RO.append(np.abs(roll)[g])
        age = fr - f0; AG.append(age[g]); RE.append(err[g]); EX.append(ex[g]); EY.append(ey[g])
    AG = np.concatenate(AG); RE = np.concatenate(RE); EX = np.concatenate(EX); EY = np.concatenate(EY)
    SC = np.concatenate(SC); RO = np.concatenate(RO); m = AG >= 3
    print('  by |ln scale|: ' + ' '.join(f'<{h}:{np.sqrt(np.mean(RE[m & (SC < h) & (SC >= l)] ** 2)):.2f}({(m & (SC < h) & (SC >= l)).mean()*100:.0f}%)' for l, h in ((0, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 9))))
    print('  by |roll| deg: ' + ' '.join(f'<{h}:{np.sqrt(np.mean(RE[m & (RO < np.radians(h)) & (RO >= np.radians(l))] ** 2)):.2f}({(m & (RO < np.radians(h)) & (RO >= np.radians(l))).mean()*100:.0f}%)' for l, h in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 360))))
    print('  signed mean (ex,ey) age0 %.2f %.2f  age>=1 %.2f %.2f' % (EX[AG == 0].mean(), EY[AG == 0].mean(), EX[AG > 0].mean(), EY[AG > 0].mean()))
    line = ' '.join(f'{lo}-{hi}:{np.sqrt(np.mean(RE[(AG >= lo) & (AG < hi)] ** 2)):.2f}' for lo, hi in ((0, 1), (1, 3), (3, 6), (6, 10), (10, 20), (20, 999)) if ((AG >= lo) & (AG < hi)).any())
    print(f'{s:18s} feats {nf} gross(>1.5px) {100 * gross / max(nf, 1):.1f}% | rms px by age {line}')
