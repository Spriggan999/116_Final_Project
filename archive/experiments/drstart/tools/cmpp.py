"""cmpp.py SUITE REFPOOL CANDPOOL [CANDPOOL...]  pooled paired comparison over replicate draws.
A pool = comma list of BIN@PHASE (BIN = host binary name in /tmp/learned-94445/bin, or est dir name with 'est:' prefix).
Per recording: mean over all runs of all draws in the pool; then paired over recordings (se over recordings).
Also prints the per-draw ALL means (spread of the draws)."""
import sys, os, json, hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import importlib

def dirof(b):
    if b.startswith('est:'): return b[4:]
    p = Path('/tmp/learned-94445/bin') / b if '/' not in b else Path(b)
    if not p.exists(): p = Path('/tmp/learned-94445/bin') / ('host_rf_' + b)
    return hashlib.sha1(p.read_bytes()).hexdigest()[:12]

def pool_vals(suite, pool):
    per = {}; draws = []
    for item in pool.split(','):
        b, ph = item.split('@'); os.environ['RF_PHASE'] = ph
        import ev; importlib.reload(ev)
        d = dirof(b); vals = {}
        for j in ev.suite(suite):
            feed, skip = j[2], j[3]; tag = f'{feed.parent.name}__{feed.name}' + (f'__s{skip}' if skip else '')
            v = json.loads((ev.EST / d / f'{tag}.json').read_text())['unaligned']
            vals.setdefault((j[0], j[1]), []).append(v); per.setdefault((j[0], j[1]), []).append(v)
        draws.append(np.mean([np.mean(v) for v in vals.values()]))
    return {k: np.mean(v) for k, v in per.items()}, draws

suite = sys.argv[1]; pools = sys.argv[2:]
res = [pool_vals(suite, p) for p in pools]
recs = sorted(res[0][0])
M = np.array([[r[0][k] for k in recs] for r in res])
names = [p.split(',')[0].split('@')[0][-12:] + f'x{len(p.split(","))}' for p in pools]
for g in sorted(set(r[0] for r in recs)) + ['ALL']:
    idx = [i for i, r in enumerate(recs) if g == 'ALL' or r[0] == g]
    line = f'  {g:5s} n={len(idx):2d} ref {M[0, idx].mean():.3f}'
    for i in range(1, len(pools)):
        d = M[i, idx] - M[0, idx]; se = d.std(ddof=1) / np.sqrt(len(d))
        line += f' | {names[i]} {M[i, idx].mean():.3f} {100 * d.mean() / M[0, idx].mean():+.1f}% (se {100 * se / M[0, idx].mean():.1f}) {int((d < 0).sum())}/{len(d)}'
    print(line)
print('  draws ALL: ' + ' | '.join(names[i] + ' ' + ' '.join(f'{x:.3f}' for x in res[i][1]) for i in range(len(pools))))
if os.environ.get('PER'):
    for ri, r in enumerate(recs): print(f'    {r[0]:4s} {r[1][:36]:36s} ' + ' '.join(f'{M[i, ri]:7.3f}' for i in range(len(pools))))
