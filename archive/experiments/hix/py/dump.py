# dump.py BIN SET... : run host BIN per flight, cache estimates (float32, 1200x7) in hix/est/<bin>/<set>__<flight>.npy
import sys, subprocess, numpy as np, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
binp=sys.argv[1]; sets=sys.argv[2:]
F=Path('/tmp/learned-94445/feeds'); OUT=Path('/var/tmp/realism-94445/hix/est')/Path(binp).name
OUT.mkdir(parents=True,exist_ok=True)
W=int(os.environ.get('W','6'))
def one(fd):
    o=OUT/(fd.parent.name+'__'+fd.name+'.npy')
    if o.exists(): return
    n=int(open(fd/'shape.txt').read().split()[0])
    t='/var/tmp/realism-94445/hix/tmp_%s_%s_%s.f64'%(Path(binp).name,fd.parent.name,fd.name)
    subprocess.run([binp,str(fd),t],capture_output=True)
    a=np.fromfile(t).reshape(n,13)[:,:7].astype(np.float32); Path(t).unlink()
    np.save(o,a)
fl=[d for s in sets for d in sorted((F/s).iterdir()) if (d/'frames.g8').exists()]
with ThreadPoolExecutor(W) as p: list(p.map(one,fl))
print('done',len(fl))
