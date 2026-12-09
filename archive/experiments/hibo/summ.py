"""summ.py: per-group summary (mean, diff, se, mean log ratio, better, worst flights) from hosteval --per-flight outputs."""
import re, sys, numpy as np
W = '/var/tmp/realism-94445/hibo/'
data = {}  # bin -> set -> list of (flight, ref, this)
for fn in ['s3s4.txt', 's2.txt', 'rt.txt']:
    b = s = None
    for line in open(W + fn):
        m = re.match(r'== (\S+)', line)
        if m: b = m.group(1); continue
        m = re.match(r'  (\S+)\s+n=', line)
        if m: s = m.group(1); continue
        m = re.match(r'      (\S+)\s+([\d.naninf]+)\s+([\d.naninf]+)', line)
        if m: data.setdefault(b, {}).setdefault(s, []).append((m.group(1), float(m.group(2)), float(m.group(3))))
G = [('s3 rooms test (32)', ['s3-test']), ('s3 warehouse test (8)', ['s3-warehouse-test']), ('s3 forest test (8)', ['s3-forest-test']),
     ('s3 test all (48)', ['s3-test', 's3-warehouse-test', 's3-forest-test']),
     ('s3 rooms dev* (24)', ['s3-dev']), ('s3 warehouse dev* (8)', ['s3-warehouse-dev']), ('s3 forest dev* (8)', ['s3-forest-dev']),
     ('s4 warehouse* (8)', ['s4-warehouse']), ('s4 forest* (8)', ['s4-forest']),
     ('big-scene s3+s4 all (104)', ['s3-dev', 's3-test', 's3-warehouse-dev', 's3-warehouse-test', 's3-forest-dev', 's3-forest-test', 's4-warehouse', 's4-forest']),
     ('stage-2 test (144)', ['agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast']),
     ('euroc-mh (9)', ['euroc-mh']), ('rt all (56)', None), ('rt Lextreme (6)', ['rt-room-Lextreme', 'rt-forest-Lextreme']),
     ('rt without Lextreme (50)', 'noext'),
     ('test 257 (s3 test+stage-2+rt+euroc)', 'test')]
for b in data:
    print('==', b, 'vs host_vhi_e5L')
    print(f'{"group":38s} {"e5":>6s} {"this":>6s} {"diff":>7s} {"se":>6s} {"logr":>7s} {"se":>6s} better  worst-3 (e5 -> this)')
    for name, sets in G:
        D = data[b]
        if sets is None: sets = [s for s in D if s.startswith('rt-')]
        elif sets == 'noext': sets = [s for s in D if s.startswith('rt-') and 'Lextreme' not in s]
        elif sets == 'test': sets = ['s3-test', 's3-warehouse-test', 's3-forest-test', 'agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast', 'euroc-mh'] + [s for s in D if s.startswith('rt-')]
        rows = [r for s in sets for r in D.get(s, [])]
        f = [r[0] for r in rows]; y = np.array([r[1] for r in rows]); x = np.array([r[2] for r in rows]); n = len(x)
        d = x - y; lr = np.log(x / y)
        w = np.argsort(-x)[:3]
        ws = ', '.join(f'{f[i][-22:]} {y[i]:.2f}->{x[i]:.2f}' for i in w)
        print(f'{name:38s} {y.mean():6.3f} {x.mean():6.3f} {d.mean():+7.3f} {d.std(ddof=1)/np.sqrt(n):6.3f} {lr.mean():+7.3f} {lr.std(ddof=1)/np.sqrt(n):6.3f} {int((d<0).sum()):3d}/{n:<3d} {ws}')
