"""fuse2.py SPEC.json OUT.json [workers] : like fuse.py, candidates = {name: [[member bin stems (DET0)], trim]}; DET1 = stem + '_n1'.
Output per sims flight / real recording: list of fused RMSEs (sims: phases 0 3 7 13 x DET0/1; real: starts x RF_PHASE 0/50 x DET0/1)."""
import sys, json, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '/var/tmp/realism-94445/proxy/tools'); import ev9, fuse
T = fuse.T; SF = fuse.SF; SETS = fuse.SETS; PH = fuse.PH
SPEC = json.loads(open(sys.argv[1]).read())
def fz(stems, trim, tag, n):
    arr = []
    for b in stems:
        f = T / b / f'{tag}.npy'
        if not f.exists(): return None
        a = np.load(f); x = np.full((n, 3), np.nan); x[:len(a)] = a; arr.append(x)
    A = np.stack(arr); alive = np.isfinite(A[..., 0]); m = alive.sum(0); S = np.nansum(A, 0); out = S / np.maximum(m, 1)[:, None]
    if trim:
        As = np.where(alive[..., None], A, np.nan); lo = np.nanmin(As, 0); hi = np.nanmax(As, 0)
        out = np.where((m >= 3)[:, None], (S - lo - hi) / np.maximum(m - 2, 1)[:, None], out)
    out[m == 0] = 0.0; return out
def one(args):
    feed, skip = args; tag = f'{feed.parent.name}__{feed.name}__s{skip}'; gp = fuse.gtpos(feed, skip); n = len(gp); r = {}
    for c, (mem, tr) in SPEC.items():
        v = []
        for det in (0, 1):
            f = fz([m + ('_n1' if det else '') for m in mem], tr, tag, n)
            v.append(np.nan if f is None else float(np.sqrt(((f - gp) ** 2).sum(1).mean())))
        r[c] = v
    return tag, r
if __name__ == '__main__':
    jobs = [(f, p) for s in SETS for f in sorted((SF / s).iterdir()) if (f / 'frames.g8').exists() for p in PH]
    real = []
    for ph in (0, 50):
        ev9.PH = ph
        for su in ('rsel2', 'rdev2'): real += [(su, j[1], j[2], j[3]) for j in ev9.suite(su)]
    real = list(dict.fromkeys(real)); jobs += [(j[2], j[3]) for j in real]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 14) as pool: R = dict(pool.map(one, jobs, chunksize=4))
    out = {'sims': {}, 'real': {}}
    for s in SETS:
        for f in sorted((SF / s).iterdir()):
            if (f / 'frames.g8').exists(): out['sims'][f'{s}__{f.name}'] = {c: [x for p in PH for x in R[f'{s}__{f.name}__s{p}'][c]] for c in SPEC}
    for su, rec, feed, skip in real:
        d = out['real'].setdefault(f'{su}__{rec}', {c: [] for c in SPEC}); tag = f'{feed.parent.name}__{feed.name}__s{skip}'
        for c in SPEC: d[c] += R[tag][c]
    Path(sys.argv[2]).write_text(json.dumps(out)); print('fuse2 done', len(out['sims']), len(out['real']))
