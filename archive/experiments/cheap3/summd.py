# summd.py PREFIX... : mean over alignment variants (files fd_PREFIXp*.txt) of dev-set means; groups s3dev (40), agdev (52)
import re,sys,glob,numpy as np
def parse(f):
    d={}
    for l in open(f):
        m=re.match(r'\s+(\S+)\s+n=\s*(\d+)\s+ref\s+([\d.]+)\s+this\s+([\d.]+)',l)
        if m and m.group(1)!='ALL': d[m.group(1)]=(int(m.group(2)),float(m.group(3)),float(m.group(4)))
    return d
G={'s3dev':['s3-dev','s3-warehouse-dev','s3-forest-dev'],'agdev':['agile-hard-dev','agile-xfast-dev','normal-dev']}
for pre in sys.argv[1:]:
    fs=sorted(glob.glob(f'fd_{pre}p*.txt')); 
    if not fs: continue
    res={g:[] for g in G}; ref={}
    per=[]
    for f in fs:
        d=parse(f); row=[]
        for g,sets in G.items():
            n=sum(d[s][0] for s in sets); a=sum(d[s][0]*d[s][2] for s in sets)/n; r=sum(d[s][0]*d[s][1] for s in sets)/n
            res[g].append(a); ref[g]=r; row.append('%.3f'%a)
        per.append('/'.join(row))
    print(f'{pre:10s} n_align={len(fs)} '+' '.join(f'{g} {ref[g]:.3f}->{np.mean(res[g]):.3f}(sd {np.std(res[g]):.3f})' for g in G),' per-align:',' '.join(per))
