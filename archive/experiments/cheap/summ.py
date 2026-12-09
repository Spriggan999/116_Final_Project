import re,sys,collections,numpy as np
def parse(fn):
    out=collections.defaultdict(list); cur=None
    for line in open(fn):
        m=re.match(r'\s+(\S+)\s+n=\s*\d+',line)
        if m and not line.strip().startswith('ALL'): cur=m.group(1); continue
        m=re.match(r'\s{6}(\S+)\s+([\d.]+)\s+([\d.]+)',line)
        if m and cur: out[cur].append((float(m.group(2)),float(m.group(3))))
    return out
def grp(s):
    if s.startswith('s3-'): return s
    if s=='hssd3': return 'hssd3 (larger houses)'
    kind=s.split('-')[1]; lvl=s.split('-',2)[2]
    return f'realism {kind.replace("forestig","forest")} '+('agile (hard/xfast)' if lvl in ('hard','xfast') else 'L-levels' if lvl in ('Ldefault','Lnoisy','Lwindy','Lextreme') else 'fast tiers (Lfast/Lhard/Lfaster)')
if __name__=="__main__":
  A=parse('/var/tmp/realism-94445/cheap/pf_c.txt'); B=parse('/var/tmp/realism-94445/cheap/pf_safe.txt')
  G=collections.defaultdict(lambda:[[],[],[]])
  for s in A:
    for (r,x),(r2,y) in zip(A[s],B[s]): g=G[grp(s)]; g[0].append(r); g[1].append(x); g[2].append(y)
  print('| set | n | const_pos mean / max | cheap_yaw mean / max | cheap_yaw_safe mean / max |')
  print('|---|---|---|---|---|')
  for k in sorted(G):
    r,x,y=map(np.array,G[k]); print(f'| {k} | {len(r)} | {r.mean():.2f} / {r.max():.2f} | {x.mean():.2f} / {x.max():.2f} | {y.mean():.2f} / {y.max():.2f} |')
