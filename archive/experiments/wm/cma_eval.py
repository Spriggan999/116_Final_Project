import sys; sys.path.insert(0,'/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/worldmodel/tools')
import run, wm, numpy as np
R = run.ROOT
c = {'v9': (R/'bin/host_wm_lin', R/'zero.txt'), 'learned_lin': (R/'bin/host_wm_linhard', R/'learned_lin.txt'),
     'cma_small': (R/'bin/host_wm_linhard', R/'cma/lin_cma.txt'), 'wm_net_p1': (run.BIN['net'], R/'runs/net/p1.txt'),
     'wm_lin_p1': (run.BIN['lin'], R/'runs/lin/p1.txt')}
fl = run.pool_flights(); h = np.array([wm.is_heldout(f'{f.parent.name}__{f.name}') for f in fl])
for name, sets in [('pool', None), ('dev', run.DEV_SETS), ('test', run.TEST_SETS)]:
    f2 = fl if sets is None else run.collect.flights_of(sets)
    r = {k: run.rmse_eval(b, w, f2) for k, (b, w) in c.items()}
    s = f'{name} ({len(f2)}):'
    for k, v in r.items():
        d = v - r['v9']
        s += f'  {k} {v.mean():.3f}' + (f' [{d.mean():+.3f} se {d.std(ddof=1)/np.sqrt(len(d)):.3f}]' if k != 'v9' else '')
        if sets is None:
            s += f' (train {v[~h].mean():.3f} held {v[h].mean():.3f})'
    print(s)
d = run.rmse_eval(*c['cma_small'], run.collect.flights_of(run.TEST_SETS)) - run.rmse_eval(*c['wm_net_p1'], run.collect.flights_of(run.TEST_SETS))
print('test cma_small - wm_net_p1: %+.3f se %.3f' % (d.mean(), d.std(ddof=1)/np.sqrt(len(d))))
