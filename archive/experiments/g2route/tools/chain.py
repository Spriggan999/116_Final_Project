"""chain.py: per-set / per-group paired comparison of 12-draw pools along the chain base->A->B->C->D (and base vs D)."""
import json, sys, numpy as np
from pathlib import Path
V = Path('/var/tmp/realism-94445')
def pool(dirs):
    return [V / d for d in dirs]
DR = [f'_p{p}' for p in (0, 3, 7, 13)]
M = {
 'base': [f'accuracy2/res/{n}{p}' for n in ('a2base', 'c_null1', 'c_null2') for p in DR],
 'A': [f'accuracy2/res/{n}{p}' for n in ('c_far4', 'c_far4_n1', 'c_far4_n2') for p in DR],
 'B': [f'oldideas/res/{n}{p}' for n in ('o_mp2t6', 'o_mp2t6_n1', 'o_mp2t6_n2') for p in DR],
 'C': [f'startfix/res/{n}{p}' for n in ('C', 'C_n1', 'C_n2') for p in DR],
 'D': [f'startfix/res/{n}{p}' for n in ('v3sm15', 'v3sm15_n1', 'v3sm15_n2') for p in DR],
}
import os
if os.environ.get('N4'):
    M = {k: v[:4] for k, v in M.items()}
extra = [a for a in sys.argv[1:] if '=' in a]
for e in extra:   # NAME=dir1,dir2,...  (relative to V)
    k, v = e.split('='); M[k] = v.split(',')
def load(dirs):
    out = {}
    for d in dirs:
        for j in (V / d).glob('*.json'):
            if j.name.startswith('real'): continue
            out.setdefault(j.stem, []).append(json.loads(j.read_text())['unaligned'])
    return out
L = {k: load(v) for k, v in M.items()}
keys = sorted(set.intersection(*[set(k for k, v in d.items() if len(v) == len(M[n])) for n, d in L.items()]))
X = {n: np.array([np.mean(L[n][k]) for k in keys]) for n in M}
Xd = {n: np.array([L[n][k] for k in keys]) for n in M}   # flights x draws
sets = [k.split('__')[0] for k in keys]
grp = ['room' if 'ProcTHOR' in k else ('warehouse' if 'warehouse' in k else 'forest') for k in keys]
def cmp(a, b, idx):
    ra, rb = X[a][idx], X[b][idx]; d = rb - ra
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
    return f'{100*d.mean()/ra.mean():+6.1f}({100*se/ra.mean():4.1f}) {int((d<0).sum()):2d}/{len(d):<2d}'
pairs = [('base', 'D'), ('base', 'A'), ('A', 'B'), ('B', 'C'), ('C', 'D')] + [(x, y) for x, y in [p.split(':') for p in []]]
for e in extra: pairs.append(('D', e.split('=')[0]))
print(f'{len(keys)} flights, 12-draw means. cells: change% (se) wins/n')
print(f'{"set":20s} {"base":>6s} ' + ' '.join(f'{a+">"+b:>17s}' for a, b in pairs))
for g in sorted(set(sets)) + ['room', 'warehouse', 'forest', 'wh-s3', 'fo-s3']:
    if g == 'wh-s3': idx = np.array([s.startswith('s3-warehouse') for s in sets])
    elif g == 'fo-s3': idx = np.array([s.startswith('s3-forest') for s in sets])
    elif g in ('room', 'warehouse', 'forest'): idx = np.array([x == g for x in grp])
    else: idx = np.array([s == g for s in sets])
    print(f'{g:20s} {X["base"][idx].mean():6.3f} ' + ' '.join(f'{cmp(a, b, idx):>17s}' for a, b in pairs))
if '--per' in sys.argv or True:
    np.save('/var/tmp/realism-94445/g2route/chain_means.npy', {'keys': keys, **{n: X[n] for n in X}, **{n+'_d': Xd[n] for n in Xd}}, allow_pickle=True)
