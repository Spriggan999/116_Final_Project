# dumpv.py BIN SET... : run host BIN per flight, save full 13-value outputs (float32 1200x13) to learnprior/est/<bin>/<set>__<flight>.npy
import sys, subprocess, numpy as np, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
binp=sys.argv[1]; sets=sys.argv[2:]
F=Path('/tmp/learned-94445/feeds'); OUT=Path('/var/tmp/realism-94445/learnprior/est')/Path(binp).name
OUT.mkdir(parents=True,exist_ok=True); W=int(os.environ.get('W','4'))
def one(fd):
    o=OUT/(fd.parent.name+'__'+fd.name+'.npy')
    if o.exists(): return
    n=int(open(fd/'shape.txt').read().split()[0]); t=str(OUT/('tmp_'+fd.parent.name+'_'+fd.name+'.f64'))
    subprocess.run([binp,str(fd),t],capture_output=True)
    try: a=np.fromfile(t).reshape(n,13).astype(np.float32); Path(t).unlink(); np.save(o,a)
    except Exception as e: print('fail',fd,e)
fl=[d for s in sets for d in sorted((F/s).iterdir()) if (d/'frames.g8').exists()]
with ThreadPoolExecutor(W) as p: list(p.map(one,fl))
print('done',len(fl))
