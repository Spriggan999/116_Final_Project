"""loo.py: D (12-draw mean, startfix) and base (12-draw) vs 4-draw g2 models, per set; change % = (X - D)/D."""
import json, sys, numpy as np
from pathlib import Path
V = Path('/var/tmp/realism-94445'); DR = [0, 3, 7, 13]
def load(dirs):
    o = {}
    for d in dirs:
        for j in (V / d).glob('*.json'):
            if not j.name.startswith('real'): o.setdefault(j.stem, []).append(json.loads(j.read_text())['unaligned'])
    return {k: np.mean(v) for k, v in o.items() if len(v) == len(dirs)}
D = load([f'startfix/res/{n}_p{p}' for n in ('v3sm15', 'v3sm15_n1', 'v3sm15_n2') for p in DR])
D0 = load([f'startfix/res/v3sm15_p{p}' for p in DR])
M = {'D0(4dr)': D0}
for m in sys.argv[1:]: M[m] = load([f'g2route/res/{m}_p{p}' for p in DR])
keys = sorted(set(D).intersection(*[set(v) for v in M.values()]))
sets = sorted(set(k.split('__')[0] for k in keys))
print('change % vs D(12 draws) [se] wins(X better)/n')
for s in sets + ['ALL']:
    ks = [k for k in keys if s == 'ALL' or k.startswith(s + '__')]; d = np.array([D[k] for k in ks]); line = f'{s:18s} n={len(ks):3d} D {d.mean():.3f}'
    for m, X in M.items():
        x = np.array([X[k] for k in ks]); df = x - d
        line += f' | {m} {100*df.mean()/d.mean():+5.1f} [{100*df.std(ddof=1)/np.sqrt(len(df))/d.mean():.1f}] {(df<0).sum()}/{len(df)}'
    print(line)
