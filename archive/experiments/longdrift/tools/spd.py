"""spd.py BIN [BIN...] --suite rsel2 [--grp mov] [--max 3] [--workers 8]: start-up speed / error curves.
For each run (first --max starts per recording of group --grp): true speed and est speed (0.5 s position differences, est in c0 frame,
compared by norm), position error |E-G| at 1,2,3,4,5,6,10 s. Prints per-run rows and group means."""
import sys, os, subprocess, argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import ev, diag
TS = [0.5, 1, 1.5, 2, 3, 4, 5, 6, 10]
ORC = os.environ.get('SPD_ORACLE', '')
def oracle_env(feed, skip, env):
    n, gt, imu, ft, Rci, cfg = diag.load(feed); R = diag.q2m(gt[:, 3:])
    if 'g' in ORC:
        fa = np.clip(np.searchsorted(ft, imu[:, 0]), 0, n - 1); up = np.einsum('nij,jk,nk->ni', R[fa], Rci, imu[:, 1:4]).mean(0); up /= np.linalg.norm(up)
        u = (R[skip] @ Rci).T @ up; env['RF_G0'] = ','.join(f'{x:.6f}' for x in u)
    if 'v' in ORC:
        a, b = max(skip - 1, 0), skip + 1; v = (gt[b, :3] - gt[a, :3]) / (ft[b] - ft[a]); vc = R[skip].T @ v
        if 'd' in ORC: vc = vc / max(np.linalg.norm(vc), 1e-6) * float(os.environ.get('SPD_VMAG', '1.2'))
        env['RF_V0'] = ','.join(f'{x:.6f}' for x in vc)
def one(b, feed, skip, tag):
    ef = Path(f'/tmp/sf-94445/spd-{tag}-{feed.name}-{skip}.f64')
    env = dict(os.environ); env['VR_SKIP'] = str(skip)
    if ORC: oracle_env(feed, skip, env)
    subprocess.run([b, str(feed), str(ef)], capture_output=True, text=True, env=env, timeout=3600)
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(ef).reshape(n, 13); ef.unlink()
    R = diag.q2m(gt[:, 3:]); G = (gt[skip:, :3] - gt[skip, :3]) @ R[skip]; E = est[skip:, :3]
    if not np.isfinite(E).all(): return None
    def sp(X, k): return np.linalg.norm(X[k + 5] - X[k - 5]) / 0.5 if k + 5 < len(X) else np.nan
    ks = [int(t * 20) for t in TS]
    vt = [sp(G, k) for k in ks]; ve = [sp(E, k) for k in ks]; er = [np.linalg.norm(E[k] - G[k]) if k < len(E) else np.nan for k in ks]
    rm = float(np.sqrt(((E - G) ** 2).sum(1).mean()))
    return vt, ve, er, rm
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('bins', nargs='+'); ap.add_argument('--suite', default='rsel2'); ap.add_argument('--grp', default='mov')
    ap.add_argument('--max', type=int, default=3); ap.add_argument('--workers', type=int, default=8); ap.add_argument('--quiet', action='store_true'); a = ap.parse_args()
    jobs = []; cnt = {}
    for j in ev.suite(a.suite):
        if j[0] != a.grp: continue
        cnt[j[1]] = cnt.get(j[1], 0) + 1
        if cnt[j[1]] <= a.max: jobs.append(j)
    bins = [b if '/' in b else '/tmp/learned-94445/bin/' + b for b in a.bins]
    allj = [(bi, b, j) for bi, b in enumerate(bins) for j in jobs]
    with ThreadPoolExecutor(a.workers) as p: res = list(p.map(lambda x: one(x[1], x[2][2], x[2][3], f'{os.getpid()}-{x[0]}'), allj))
    R = {(x[0], x[2][1], x[2][3]): r for x, r in zip(allj, res)}
    print('t(s): ' + ' '.join(f'{t:5.1f}' for t in TS))
    for bi, b in enumerate(bins):
        print(f'== {Path(b).name}')
        V = []
        for j in jobs:
            r = R[(bi, j[1], j[3])]
            if r is None: print(f'  {j[1][:28]:28s} s{j[3]:4d} FAIL'); continue
            vt, ve, er, rm = r; V.append((vt, ve, er, rm))
            if not a.quiet:
                print(f'  {j[1][6:30]:24s} s{j[3]:4d} vt ' + ' '.join(f'{x:4.1f}' for x in vt) + ' | ve ' + ' '.join(f'{x:4.1f}' for x in ve)
                  + ' | err ' + ' '.join(f'{x:4.1f}' for x in er) + f' | rmse {rm:.2f}')
        V = np.array([np.r_[v[0], v[1], v[2], v[3]] for v in V], float); m = np.nanmean(V, 0); k = len(TS)
        print(f'  MEAN n={len(V)} vt ' + ' '.join(f'{x:4.2f}' for x in m[:k]) + ' | ve/vt ' + ' '.join(f'{x:4.2f}' for x in np.nanmean(V[:, k:2*k] / V[:, :k], 0))
              + ' | err ' + ' '.join(f'{x:4.2f}' for x in m[2*k:3*k]) + f' | rmse {m[-1]:.3f}')
