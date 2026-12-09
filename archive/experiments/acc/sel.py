# sel.py NAME... [--test]: grouped paired eval vs rb (host_ll_rbverify), weighted score rooms 1/2, warehouses 1/4, forests 1/4
import sys, os, glob, numpy as np
sys.path.insert(0,'/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/hosttools')
from hosteval import evaluate, FEEDS
from pathlib import Path
test='--test' in sys.argv; names=[a for a in sys.argv[1:] if not a.startswith('--')]
per='--per' in sys.argv
def sets(pat): return sorted(p.name for p in FEEDS.iterdir() if glob.fnmatch.fnmatch(p.name,pat))
if not test:
    G={'room':{'s3-dev':['s3-dev'],'rd-room':sets('rd-room-*'),'agile-dev':['agile-hard-dev','agile-xfast-dev'],'normal-dev':['normal-dev']},
       'wh':{'s3-wh-dev':['s3-warehouse-dev'],'s4-wh':['s4-warehouse'],'rd-wh':sets('rd-warehouse-*')},
       'forest':{'s3-for-dev':['s3-forest-dev'],'rd-forest':sets('rd-forest*'),'s4-forest':sets('s4-forest')}}
else:
    G={'room':{'s3-test':['s3-test'],'rt-room':sets('rt-room-*'),'st2-test':['agile-hard-test','agile-xfast-test','fresh-hard','fresh-xfast','heldout','test2-hard','test2-xfast']},
       'wh':{'s3-wh-test':['s3-warehouse-test'],'rt-wh':sets('rt-warehouse-*')},
       'forest':{'s3-for-test':['s3-forest-test'],'rt-forest':sets('rt-forest-*')},
       'real':{'euroc':['euroc-mh']}}
W={'room':0.5,'wh':0.25,'forest':0.25,'real':0}
def flights(ss): return [d for s in ss for d in sorted((FEEDS/s).iterdir()) if (d/'frames.g8').exists()]
ref='/tmp/learned-94445/bin/host_ll_rbverify'
for n in names:
    b=n if n.startswith('/') else f'/var/tmp/acc-94445/bin/host_{n}'
    print(f'== {n}')
    tot_r=tot_t=0
    for g,sub in G.items():
        gr=[];gt=[]
        for k,ss in sub.items():
            fl=flights(ss)
            if not fl: continue
            r=np.array([x['rmse'] for x in evaluate(ref,fl,6)]); t=np.array([x['rmse'] for x in evaluate(b,fl,6)])
            inc=sum(x['frames']<1 for x in evaluate(b,fl,6))
            d=t-r; gr.append(r.mean()); gt.append(t.mean())
            print(f'  {g:6s} {k:11s} n={len(fl):3d} rb {r.mean():6.3f} max {r.max():6.2f} | this {t.mean():6.3f} max {t.max():6.2f}  diff {d.mean():+.3f} (se {d.std(ddof=1)/np.sqrt(len(d)):.3f}) better {int((d<0).sum())}/{len(d)}')
            if per:
                for f,a,c in zip(fl,r,t): print(f'      {f.name:36s} {a:7.3f} {c:7.3f}')
        tot_r+=W[g]*np.mean(gr); tot_t+=W[g]*np.mean(gt)
    print(f'  SCORE rb {tot_r:.3f} this {tot_t:.3f}')
