"""fuse.py: offline ensembles from single-member trajectories (/dev/shm/proxy/mtraj, tools/mrun.py; fusion verified exact vs
ensemble binaries). Per candidate: per-flight 8-draw mean RMSE on s5-matched sims (DET0/1 x phases 0 3 7 13) and per-recording
mean on real rsel2/rdev2 (DET0/1 x RF_PHASE 0/50). Writes /dev/shm/proxy/fuse.json for score.py."""
import sys, json, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '/var/tmp/realism-94445/proxy/tools'); import ev9
T = Path('/dev/shm/proxy/mtraj'); SF = Path('/dev/shm/proxy/feeds')
D5 = ['base', 'mf40', 'spx', 'w13', 'z26']
CANDS = {   # name: (members, trim, k1)
 'D': (D5, 0, 0), 'C1': (['base', 'mf40', 'spx', 'a15', 'a20'], 0, 0), 'C2': (['base', 'mf40', 'spx', 'a15', 'a20'], 1, 0),
 'C3': (D5, 1, 0), 'C4': (D5 + ['a15'], 0, 0), 'C5': (D5 + ['a15', 'a20'], 1, 0),
 'P9': (D5 + ['a15', 'a20', 'a15s3', 'a15z'], 1, 0)}
for n in ['D', 'C1', 'C2', 'C3', 'C4', 'C5']: CANDS[n + 'k'] = (CANDS[n][0], CANDS[n][1], 1)
SETS = ['s5-room', 's5-warehouse-m', 's5-forest', 's5-forest-y']; PH = [0, 3, 7, 13]
def q2m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def gtpos(feed, skip):
    n = int((feed / 'shape.txt').read_text().split()[0]); g = np.fromfile(feed / 'gt.f64').reshape(n, 7)
    p = g[skip:, :3]
    if skip > 0: R0 = q2m(g[skip, 3:]); p = (p - g[skip, :3]) @ R0   # R0^T d
    return p
def fused(members, trim, k1, det, tag, n):
    arr = []; 
    for m in members:
        b = f"sf_mb_{m}{'_k' if k1 else ''}{'_n1' if det else ''}"; f = T / b / f'{tag}.npy'
        if not f.exists(): return None
        a = np.load(f); x = np.full((n, 3), np.nan); x[:len(a)] = a; arr.append(x)
    A = np.stack(arr); alive = np.isfinite(A[..., 0]); m = alive.sum(0)
    S = np.nansum(A, 0); out = S / np.maximum(m, 1)[:, None]
    if trim:
        As = np.where(alive[..., None], A, np.nan); lo = np.nanmin(As, 0); hi = np.nanmax(As, 0)
        t = (S - lo - hi) / np.maximum(m - 2, 1)[:, None]; out = np.where((m >= 3)[:, None], t, out)
    out[m == 0] = 0.0
    return out
def one(args):
    feed, skip = args; tag = f'{feed.parent.name}__{feed.name}__s{skip}'; gp = gtpos(feed, skip); n = len(gp); r = {}
    for c, (mem, tr, k1) in CANDS.items():
        v = []
        for det in (0, 1):
            f = fused(mem, tr, k1, det, tag, n)
            v.append(np.nan if f is None else float(np.sqrt(((f - gp) ** 2).sum(1).mean())))
        r[c] = v
    return tag, r
if __name__ == '__main__':
    jobs = []
    for s in SETS:
        for f in sorted((SF / s).iterdir()):
            if (f / 'frames.g8').exists(): jobs += [(f, p) for p in PH]
    real = []
    for ph in (0, 50):
        ev9.PH = ph
        for su in ('rsel2', 'rdev2'): real += [(su, j[1], j[2], j[3]) for j in ev9.suite(su)]
    real = list(dict.fromkeys(real)); jobs += [(j[2], j[3]) for j in real]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as pool: R = dict(pool.map(one, jobs, chunksize=4))
    out = {'sims': {}, 'real': {}}
    for s in SETS:
        for f in sorted((SF / s).iterdir()):
            if not (f / 'frames.g8').exists(): continue
            key = f'{s}__{f.name}'; out['sims'][key] = {c: [x for p in PH for x in R[f'{s}__{f.name}__s{p}'][c]] for c in CANDS}
    for su, rec, feed, skip in real:
        d = out['real'].setdefault(f'{su}__{rec}', {c: [] for c in CANDS}); tag = f'{feed.parent.name}__{feed.name}__s{skip}'
        for c in CANDS: d[c] += R[tag][c]
    Path('/dev/shm/proxy/fuse.json').write_text(json.dumps(out)); print('fuse done', len(out['sims']), len(out['real']))
