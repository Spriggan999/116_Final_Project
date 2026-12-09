import sys, re, collections
import numpy as np
G = collections.defaultdict(list)
for line in open(sys.argv[1]):
    p = line.split(); s, f = p[0], p[1]
    g = 'real' if s.startswith('real') else ('forest' if 'forest' in f else 'warehouse' if 'warehouse' in f else 'room')
    mem = [m for m in line.split('SMD ')[1:]]
    for m in mem:
        t = m.split(); d = {t[i]: float(t[i + 1]) for i in range(0, len(t) - 1, 2) if re.fullmatch(r'[a-z0-9]+', t[i])}
        d['n'] = 1; G[g].append(d)
keys = ['frames', 'made', 'madez', 'gate', 'age', 'proj', 'view', 'trk', 'try', 'inwin', 'ncc', 'uniq', 'lk', 'hit', 'good', 'bad', 'perr50', 'perr90', 'herr50', 'herr90', 'rmean']
print('group      members ' + ' '.join(f'{k:>6s}' for k in keys))
for g, L in sorted(G.items()):
    print(f'{g:10s} {len(L):5d}   ' + ' '.join(f'{np.mean([d.get(k, np.nan) for d in L]):6.1f}' for k in keys))
