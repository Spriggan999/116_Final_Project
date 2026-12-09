"""Paired unaligned ATE from the result caches (works after frames are deleted):
    python paired_ec.py BIN_A SET_A BIN_B SET_B [--map a:b]   (os101 via evalreal cache or pe cache; --map renames flights of A)"""
import sys, json, hashlib, numpy as np
from pathlib import Path
EC = Path('/var/tmp/realism-94445/real2/evalcache'); PC = Path('/var/tmp/realism-94445/vreal/cache')
def res(b, s):
    raw = Path(b).read_bytes(); out = {}
    for f in (PC / hashlib.sha1(raw).hexdigest()[:12] / 'none').glob(f'{s}__*.txt'): out[f.stem.split('__', 1)[1]] = float(f.read_text().split()[1])
    for f in (EC / hashlib.sha1(raw).hexdigest()[:16]).glob(f'{s}__*.json'): out[f.stem.split('__', 1)[1]] = json.loads(f.read_text())['unaligned']
    return out
a = sys.argv[1:]; mp = None
if '--map' in a: i = a.index('--map'); mp = a[i + 1].split(':'); del a[i:i + 2]
A, B = res(a[0], a[1]), res(a[2], a[3])
names = sorted(n for n in A if (n.replace(*mp) if mp else n) in B)
x = np.array([A[n] for n in names]); y = np.array([B[n.replace(*mp) if mp else n] for n in names]); d = y - x; n = len(d)
se = d.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
la = 'os' if 'vhix' in a[0] else 'dup'; lb = 'os' if 'vhix' in a[2] else 'dup'
print(f'  {la}:{a[1]:16s} -> {lb}:{a[3]:16s} n={n:2d}  A {x.mean():.3f}  B {y.mean():.3f}  diff {d.mean():+.3f} (se {se:.3f})  rel {100 * d.mean() / x.mean():+.1f}%  B better {int((d < 0).sum())}/{n}')
