"""tier.py: deltas split by autopilot tier (store/<set>/<flight>/generation.json) per group."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/proxy/tools'); import s5an
ST = Path('/tmp/proxy-94445/store')
def tier(k):
    s, f = k.split('__'); p = ST / s / f / 'generation.json'
    return json.loads(p.read_text())['tier'] if p.exists() else '?'
L = s5an.L
for a, b in (('v4', 'D'), ('D', 'Dg'), ('D', 'k1'), ('D', 'e4k1'), ('D', 'Dt3')):
    for g in ('room', 'warehouse', 'forest'):
        ks = [k for k in L['D'] if k.startswith('s5-') and s5an.grp(k) == g and s5an.full(a, k, 8) and s5an.full(b, k, 8)]
        T = {}
        for k in ks: T.setdefault(tier(k), []).append(k)
        line = f'{b}/{a} {g:9s}'
        for t, kk in sorted(T.items()):
            x = np.array([np.mean(L[a][k]) for k in kk]); y = np.array([np.mean(L[b][k]) for k in kk])
            line += f' | {t} n{len(kk)} {100*(y.mean()/x.mean()-1):+5.1f} (ATE {x.mean():.2f})'
        print(line)
