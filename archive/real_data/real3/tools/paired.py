"""paired unaligned ATE: python paired.py BIN_A SET_A BIN_B SET_B  (flights matched by name; uses pe.py's cache)"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/vreal/py')
import types
_src = Path('/var/tmp/realism-94445/vreal/py/pe.py').read_text().rsplit('\nmain()', 1)[0]   # pe.py calls main() on import
pe = types.ModuleType('pe'); exec(compile(_src, 'pe.py', 'exec'), pe.__dict__)
ba, sa, bb, sb = sys.argv[1:5]
fa = pe.flights([sa]); fb = {d.name: (s, d) for s, d in pe.flights([sb])}
x, y, names = [], [], []
for s, d in fa:
    if d.name in fb:
        x.append(pe.one(ba, '', s, d)[0]); y.append(pe.one(bb, '', *fb[d.name])[0]); names.append(d.name)
x, y = np.array(x), np.array(y); d = y - x; n = len(d)
se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
la = 'os' if 'vhix' in ba else 'dup'; lb = 'os' if 'vhix' in bb else 'dup'
wh = np.array(['warehouse' in k for k in names])
extra = ' '.join(f'{k} A {x[m].mean():.3f} B {y[m].mean():.3f} ({m.sum()})' for k, m in (('wh', wh), ('fo', ~wh)) if m.any())
print(f'  {la}:{sa:18s} -> {lb}:{sb:18s} n={n:2d}  A {x.mean():.3f}  B {y.mean():.3f}  diff {d.mean():+.3f} (se {se:.3f})  rel {100 * d.mean() / x.mean():+.1f}%  B better {int((d < 0).sum())}/{n}   [{extra}]')
