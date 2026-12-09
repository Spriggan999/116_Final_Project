# sws.py NAME... : dev summary of sweep variants (mean over alignments 3,5): ALL, s3dev, agdev
import re,sys,glob,numpy as np
def parse(f):
    d={}
    for l in open(f):
        m=re.match(r'\s+(\S+)\s+n=\s*(\d+)\s+ref\s+([\d.]+)\s+this\s+([\d.]+)',l)
        if m: d[m.group(1)]=(int(m.group(2)),float(m.group(3)),float(m.group(4)))
    return d
G={'s3dev':['s3-dev','s3-warehouse-dev','s3-forest-dev'],'agdev':['agile-hard-dev','agile-xfast-dev','normal-dev']}
names=sys.argv[1:] or sorted({re.match(r'fd_s(.*)p\d\.txt',f).group(1) for f in glob.glob('fd_s*p[35].txt')})
for n in names:
    fs=[f'fd_s{n}p{p}.txt' for p in (3,5)]
    try: ds=[parse(f) for f in fs]
    except FileNotFoundError: continue
    out=[]
    for g,sets in [('ALL',['ALL'])]+list(G.items()):
        v=[sum(d[s][0]*d[s][2] for s in sets)/sum(d[s][0] for s in sets) for d in ds]; out.append(f'{g} {np.mean(v):.3f}')
    w=[0.5*d['s3-dev'][2]+0.25*d['s3-warehouse-dev'][2]+0.25*d['s3-forest-dev'][2] for d in ds]
    ag=[(d['agile-hard-dev'][2]+d['agile-xfast-dev'][2])/2 for d in ds]; nd=[d['normal-dev'][2] for d in ds]
    print(f'{n:14s}',' '.join(out),' s3W %.3f agile %.3f normal %.3f'%(np.mean(w),np.mean(ag),np.mean(nd)),' per-align s3W',' '.join('%.3f'%x for x in w))
