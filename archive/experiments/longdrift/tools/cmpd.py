"""cmpd.py SUITE REFDIR CANDDIR [CANDDIR...] : paired per-recording comparison of est/<dir> json results (as ev.py), RF_PHASE respected.
A dir may be given as NAME (est/NAME). Missing runs -> error."""
import sys, json, os
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import ev
suite = sys.argv[1]; dirs = sys.argv[2:]
jobs = ev.suite(suite)
def val(d, j):
    feed, skip = j[2], j[3]; tag = f'{feed.parent.name}__{feed.name}' + (f'__s{skip}' if skip else '')
    return json.loads((ev.EST / d / f'{tag}.json').read_text())['unaligned']
R = np.array([[val(d, j) for j in jobs] for d in dirs])
recs = sorted(set((j[0], j[1]) for j in jobs))
M = np.array([[np.mean([R[i, k] for k, j in enumerate(jobs) if (j[0], j[1]) == r]) for r in recs] for i in range(len(dirs))])
for g in sorted(set(r[0] for r in recs)) + ['ALL']:
    idx = [i for i, r in enumerate(recs) if g == 'ALL' or r[0] == g]
    line = f'  {g:5s} n={len(idx):2d} ref {M[0, idx].mean():.3f}'
    for i in range(1, len(dirs)):
        d = M[i, idx] - M[0, idx]; se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        line += f' | {dirs[i][-14:]} {M[i, idx].mean():.3f} {100 * d.mean() / M[0, idx].mean():+.1f}% (se {100 * se / M[0, idx].mean():.1f}) {int((d < 0).sum())}/{len(d)}'
    print(line)
if os.environ.get('PER'):
    for ri, r in enumerate(recs): print(f'    {r[0]:4s} {r[1][:36]:36s} ' + ' '.join(f'{M[i, ri]:7.3f}' for i in range(len(dirs))))
