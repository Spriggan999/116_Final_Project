import re,sys
def parse(f):
    d={}
    for l in open(f):
        m=re.match(r'\s+(\S+)\s+n=\s*(\d+)\s+ref\s+([\d.]+)\s+this\s+([\d.]+)',l)
        if m and m.group(1)!='ALL': d[m.group(1)]=(int(m.group(2)),float(m.group(3)),float(m.group(4)))
    return d
G={'s3W':None,'agile':['agile-hard-dev','agile-xfast-dev'],'normal':['normal-dev'],'Lslow':['rd-room-Ldefault','rd-room-Lnoisy','rd-room-Lwindy','rd-forest-Ldefault','rd-forest-Lnoisy','rd-forest-Lwindy','rd-warehouse-Ldefault','rd-warehouse-Lwindy','rd-forestig-Lnoisy','rd-forest-Lextreme','rd-room-Lextreme','rd-warehouse-Lextreme'],
   'Lfast':['rd-room-Lfast','rd-room-Lfaster','rd-room-Lhard','rd-forest-Lfaster','rd-forest-Lhard','rd-warehouse-Lfast','rd-warehouse-Lfaster','rd-warehouse-Lhard','rd-forestig-Lfast','rd-forestig-Lfaster','rd-forestig-Lhard']}
def m(d,sets,i):
    n=sum(d[s][0] for s in sets if s in d); return sum(d[s][0]*d[s][i] for s in sets if s in d)/max(n,1)
for f in sys.argv[1:]:
    d=parse(f); out=[]
    for i,lab in ((1,'ref'),(2,f.split('_',1)[1][:-4])):
        s3w=0.5*d['s3-dev'][i]+0.25*d['s3-warehouse-dev'][i]+0.25*d['s3-forest-dev'][i]
        out.append(f"{lab:8s} s3W {s3w:.3f} agile {m(d,G['agile'],i):.3f} normal {m(d,G['normal'],i):.3f} Lslow {m(d,G['Lslow'],i):.3f} Lfast {m(d,G['Lfast'],i):.3f}")
    print(' | '.join(out))
