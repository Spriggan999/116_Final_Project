"""router.py: per-run features (causal by frame 30) + benefit of a forced-on variant; leave-one-recording-out CV of tiny routers."""
import sys, json, os, numpy as np
from sim import *
DR = [('host_rf_rf_os4', 0), ('host_rf_rf_os4', 50), ('host_rf_rf_os4_n1', 0), ('host_rf_rf_os4_n1', 50), ('host_rf_rf_os4_n2', 0), ('host_rf_rf_os4_n2', 50)]
VARS = {'gF0.8': dict(cv=1, mode='floor', s0=0.8, T1=1, T2=2, gate=(10, 30, 1e9, 10)),
        'gF1.0': dict(cv=1, mode='floor', s0=1.0, T1=1, T2=2, gate=(10, 30, 1e9, 10)),
        'gE1.0': dict(cv=1, mode='floor', dir='est', s0=1.0, T1=1, T2=2, gate=(10, 30, 1e9, 10)),
        'm2': dict(cv=1, mode='mult', m0=2.0, T1=2, T2=2.01, gate=(10, 30, 1e9, 10))}
FN = ['nu', 'cosF', 'spd', 'jit', 'gyr']
def table():
    rows = []
    for suite in ['rsel2', 'rdev2']:
        for b, ph in DR:
            nd = json.load(open(f'/var/tmp/realism-94445/drstart/res/nu_Cdbg{b.replace("host_rf_rf_os4", "")}_p{ph}.json'))
            for r in runs(suite, b, ph):
                r['nu'] = np.array(nd[f"{suite}|{r['feed'].parent.name}__{r['feed'].name}|{r['skip']}"]['nu']).mean(1)
                prep(r); h = r['h']; v = h[10:31, 7:10]; sp = np.linalg.norm(v, axis=1)
                f = dict(nu=r['nu'][10:30].mean(), cosF=np.mean(v[:, 2] / np.maximum(sp, 1e-6)), spd=sp.mean(), jit=r['jit'],
                         gyr=np.linalg.norm(r['w'][:31], axis=1).mean())
                ben = {k: run_cv(r, dict(P))[0] - r['un'] for k, P in VARS.items()}
                rows.append(dict(suite=suite, group=r['group'], rec=r['rec'], draw=f'{b}@{ph}', un=r['un'], mov=r['jit'] > 1.0, f=f, ben=ben))
    return rows
if __name__ == '__main__':
    rows = table()
    json.dump(rows, open('/var/tmp/realism-94445/drstart/res/router_rows.json', 'w'), default=float)
    print(len(rows), 'rows')
