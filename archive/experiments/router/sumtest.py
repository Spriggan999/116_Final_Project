import sys, re, numpy as np
G = {'s3 rooms': ['s3-test'], 's3 wh': ['s3-warehouse-test'], 's3 forest': ['s3-forest-test'], 's4 wh': ['s4-warehouse'], 's4 forest': ['s4-forest'],
     'stage-2 144': ['agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast'], 'euroc': ['euroc-mh']}
for fn in sys.argv[1:]:
    cur = None; d = {}
    for l in open(fn):
        m = re.match(r'  (\S+)\s+n=', l)
        if m: cur = m.group(1); d[cur] = []; continue
        m = re.match(r'      (\S+)\s+([\d.naN]+)\s+([\d.naN]+)', l)
        if m and cur: d[cur].append((float(m.group(2)), float(m.group(3))))
    rt = [s for s in d if s.startswith('rt-')]
    groups = dict(G); groups['rt 56'] = rt
    print(fn.split('/')[-1])
    allr = []
    res = {}
    for g, ss in groups.items():
        x = np.array([p for s in ss for p in d.get(s, [])]);
        if not len(x): continue
        r, t = x[:, 0], x[:, 1]; dd = t - r; res[g] = (r.mean(), t.mean())
        print(f'  {g:12s} n={len(x):3d} ref {r.mean():.3f} this {t.mean():.3f} diff {dd.mean():+.3f} (se {dd.std(ddof=1)/np.sqrt(len(x)):.3f}) better {(dd<0).sum()}/{len(x)}  worst5 ref {np.sort(r)[-5:].mean():.3f} this {np.sort(t)[-5:].mean():.3f}')
        allr.append(x)
    x = np.concatenate(allr); dd = x[:, 1] - x[:, 0]
    print(f'  ALL          n={len(x)} ref {x[:,0].mean():.3f} this {x[:,1].mean():.3f} diff {dd.mean():+.3f} (se {dd.std(ddof=1)/np.sqrt(len(x)):.3f}) better {(dd<0).sum()}/{len(x)}')
    w = lambda i: 0.5 * res['s3 rooms'][i] + 0.25 * (res['s3 wh'][i] + res['s4 wh'][i]) / 2 + 0.25 * (res['s3 forest'][i] + res['s4 forest'][i]) / 2
    print(f'  BIG-SCENE weighted: ref {w(0):.3f} this {w(1):.3f} ratio {w(1)/w(0):.3f}')
