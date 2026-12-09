"""fusereal.py : fusion variants on res/rdump/*.mem (ev.py suites), per-recording mean over starts, paired vs mean fusion."""
import sys, os, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); from diag import qmat
from fuse import variants, gt_rebased
D = Path('/var/tmp/realism-94445/accuracy2/res/rdump'); F = Path('/tmp/learned-94445/feeds')
SETDIR = {'real2-dev': F / 'real2-dev', 'euroc-mh': Path('/var/tmp/realism-94445/real/feeds/euroc-mh'), 'm3x': Path('/var/tmp/realism-94445/realfix/feeds/m3x'), 'real2-test': F / 'real2-test'}
res = {}
for mf in sorted(D.glob('*.mem')):
    g, s, rec, sk = mf.stem.split('__'); k = int(sk[1:])
    G = gt_rebased(SETDIR[s] / rec, k); M = np.fromfile(mf).reshape(-1, 5, 13)[:, :, :3]; T = min(len(G), len(M))
    for v, P in variants(M[:T]).items():
        e = np.sum((P - G[:T]) ** 2, 1); e = np.where(np.isfinite(e), e, np.sum(G[:T] ** 2, 1))
        res.setdefault(v, {}).setdefault((g, s + '/' + rec), []).append(float(np.sqrt(e.sum() / len(G))))
json.dump({v: {f'{a}|{b}': x for (a, b), x in d.items()} for v, d in res.items()}, open('/var/tmp/realism-94445/accuracy2/res/rdump_fused.json', 'w'))
recs = sorted(res['mean']); base = np.array([np.mean(res['mean'][r]) for r in recs])
print(f'{len(recs)} recordings, {sum(len(res["mean"][r]) for r in recs)} runs; mean-fusion ref per group:', {g: round(float(base[[r[0] == g for r in recs]].mean()), 3) for g in sorted(set(r[0] for r in recs))})
for v in res:
    if v == 'mean': continue
    x = np.array([np.mean(res[v][r]) for r in recs]); line = f'{v:10s}'
    for g in sorted(set(r[0] for r in recs)) + ['ALL']:
        m = np.array([g == 'ALL' or r[0] == g for r in recs]); d = x[m] - base[m]
        line += f' | {g} {100 * d.mean() / base[m].mean():+.1f}% (se {100 * d.std(ddof=1) / np.sqrt(m.sum()) / base[m].mean():.1f}) {int((d < 0).sum())}/{m.sum()}'
    print(line)
