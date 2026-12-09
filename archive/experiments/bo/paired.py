import json, sys, numpy as np
E = '/var/tmp/realism-94445/bo/evals/'
model, a, b, sets = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 'test'
A = json.load(open(f'{E}{model}/{a}__{sets}.json'))['res']; B = json.load(open(f'{E}{model}/{b}__{sets}.json'))['res']
groups = {}
for k in A:
    s = k.split('/')[0]
    g = 'rt-' + s.split('-')[1] if s.startswith('rt-') else ('stage2-test' if s.split('-')[0] in ('agile', 'fresh', 'heldout', 'test2') else s)
    groups.setdefault(g, []).append(k)
groups['ALL'] = list(A)
for g, ks in groups.items():
    x = np.array([A[k] for k in ks]); y = np.array([B[k] for k in ks]); d = y - x; lr = np.log(np.maximum(y, .02) / np.maximum(x, .02))
    print(f'{g:18s} n={len(ks):3d} {a} {x.mean():6.3f}  {b} {y.mean():6.3f}  diff {d.mean():+.3f} (se {d.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else 0:.3f})  better {(d<0).sum()}/{len(d)}  logratio {lr.mean():+.3f} (se {lr.std(ddof=1)/np.sqrt(len(d)) if len(d)>1 else 0:.3f})')
