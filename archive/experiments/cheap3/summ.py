import re,sys,glob
G={'s3dev':['s3-dev','s3-warehouse-dev','s3-forest-dev'],'s3test':['s3-test','s3-warehouse-test','s3-forest-test'],'s4':['s4-warehouse','s4-forest'],
   'st2test':['agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast']}
def parse(f):
    d={}
    for l in open(f):
        m=re.match(r'\s+(\S+)\s+n=\s*(\d+)\s+ref\s+([\d.]+)\s+this\s+([\d.]+)',l)
        if m and m.group(1)!='ALL': d[m.group(1)]=(int(m.group(2)),float(m.group(3)),float(m.group(4)))
    return d
def agg(d,sets,i):
    n=sum(d[s][0] for s in sets if s in d); return sum(d[s][0]*d[s][i] for s in sets if s in d)/max(n,1), n
def W(d,sets,i): r=[d[s][i] for s in sets]; return 0.5*r[0]+0.25*r[1]+0.25*r[2]
for f in sys.argv[1:]:
    d=parse(f); L=[s for s in d if '-L' in s]
    out=[]
    for g,sets in list(G.items())+[('L',L)]:
        a,n=agg(d,sets,2); r,_=agg(d,sets,1); out.append(f'{g}({n}) {r:.3f}->{a:.3f}')
    out.append('s3testW %.3f->%.3f'%(W(d,G['s3test'],1),W(d,G['s3test'],2)))
    print(f.split('/')[-1],' | '.join(out))
