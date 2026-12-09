import sys, json; sys.path.insert(0,'/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/worldmodel/tools')
import run, numpy as np
R = run.ROOT
groups = {'stage2 test (144)': ['agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast'],
          'realistic test rt-* (56)': [s for s in run.TEST_SETS if s.startswith('rt-')]}
cands = {'v9_adapted': (R/'bin/host_wm_lin', R/'zero.txt'), 'learned_lin': (R/'bin/host_wm_linhard', R/'learned_lin.txt')}
for spec in sys.argv[1:]:
    name, kind, it = spec.split(':')
    cands[f'{name} p{it}'] = (run.BIN[kind], R/'runs'/name/f'p{it}.txt')
out = {}
for g, sets in list(groups.items()) + [('ALL', [s for v in groups.values() for s in v])]:
    fl = run.collect.flights_of(sets)
    res = {k: run.rmse_eval(b, w, fl) for k, (b, w) in cands.items()}
    print(f'== {g}: {len(fl)} flights')
    for k, v in res.items():
        line = f'  {k:16s} {v.mean():.4f}'
        for ref in ('v9_adapted', 'learned_lin'):
            if k != ref:
                d = v - res[ref]
                line += f'  vs {ref} {d.mean():+.4f} (se {d.std(ddof=1)/np.sqrt(len(d)):.4f}, better {(d<0).sum()}/{len(d)})'
        print(line)
        out.setdefault(g, {})[k] = float(v.mean())
json.dump(out, open(R/'test_results.json','w'), indent=1)
