import sys, re, numpy as np
rows = []; cur = None
for l in open(sys.argv[1]):
    m = re.match(r'\s+(\S+)\s+n=\s*\d+', l)
    if m and not l.startswith('      '): cur = m.group(1); continue
    m = re.match(r'\s{6}(\S+)\s+([-\d.naninf]+)\s+([-\d.naninf]+)$', l)
    if m and cur and cur != 'ALL': rows.append((cur, float(m.group(2)), float(m.group(3))))
    if l.startswith('=='): print(l.strip())
def grp(s):
    if s.startswith('s3-warehouse'): return 's3-wh'
    if s.startswith('s3-forest'): return 's3-forest'
    if s.startswith('s3-'): return 's3-rooms'
    if s.startswith('rd-') or s.startswith('rt-'): return 'real-cam(' + s[:2] + ')'
    if s.startswith('s4-'): return 's4'
    return 'stage2'
G = {}
for s, r, x in rows: G.setdefault(grp(s), []).append((r, x))
G['ALL'] = [(r, x) for s, r, x in rows]
for k, v in G.items():
    a = np.array(v); d = a[:, 1] - a[:, 0]; n = len(a)
    srt = np.sort(a[:, 1])[::-1]
    print(f'  {k:14s} n={n:3d} ref {a[:,0].mean():6.3f} this {a[:,1].mean():6.3f} diff {d.mean():+.3f} (se {d.std(ddof=1)/np.sqrt(n):.3f}) better {(d<0).sum()}/{n} worst5 {srt[:5].mean():.2f}')
