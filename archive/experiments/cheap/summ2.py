import re,collections,numpy as np
from summ import parse, grp
names=['c','safe','gp','gpsafe']
R={n:parse(f'/var/tmp/realism-94445/cheap/pf_{n}.txt') for n in names}
G=collections.defaultdict(lambda:collections.defaultdict(list))
for s in R['c']:
    for n in names:
        for r,x in R[n][s]: G[grp(s)]['const'].append(r) if n=='c' else None; G[grp(s)][n].append(x)
print('| set | n | const_pos | cheap_yaw (347) | cheap_yaw_safe (541) | cheap_gp (12.9k) | cheap_gp_safe (13.1k) |')
print('|---|---|---|---|---|---|---|')
for k in sorted(G):
    g=G[k]; row=[f'{np.mean(g[n]):.2f} / {np.max(g[n]):.2f}' for n in ['const']+names]
    print(f'| {k} | {len(g["const"])} | '+' | '.join(row)+' |')
