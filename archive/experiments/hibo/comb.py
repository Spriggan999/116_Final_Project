import re, numpy as np
exec(open('summ.py').read().split("G = [")[0])
S3T = ['s3-test', 's3-warehouse-test', 's3-forest-test']; S4 = ['s4-warehouse', 's4-forest']; S3D = ['s3-dev', 's3-warehouse-dev', 's3-forest-dev']
S2 = ['agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast']
for b in data:
    D = data[b]
    RT = [s for s in D if s.startswith('rt-') and 'Lextreme' not in s]
    for name, sets in [('s3test+s4+stage2 (208)', S3T + S4 + S2), ('s3 all+s4+stage2 (248)', S3T + S3D + S4 + S2),
                       ('all except Lextreme (307)', S3T + S3D + S4 + S2 + ['euroc-mh'] + RT)]:
        rows = [r for s in sets for r in D[s]]; y = np.array([r[1] for r in rows]); x = np.array([r[2] for r in rows]); n = len(x)
        d = x - y; lr = np.log(x / y)
        print(f'{b:18s} {name:28s} e5 {y.mean():.3f} this {x.mean():.3f} ratio {x.mean()/y.mean():.3f} diff {d.mean():+.3f} ({d.std(ddof=1)/np.sqrt(n):.3f}) logr {lr.mean():+.3f} ({lr.std(ddof=1)/np.sqrt(n):.3f}) better {int((d<0).sum())}/{n}')
