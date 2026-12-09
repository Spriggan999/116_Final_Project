import numpy as np, sys, glob, subprocess, os
exec(open('bgcmp.py').read().split('for s in sys.argv[2:]')[0].replace('B=sys.argv[1]','').replace('E=[]',''))
R=[]
for s in sys.argv[1:]:
    for d in sorted(glob.glob(f'/tmp/learned-94445/feeds/{s}/*/')):
        if '.tmp' in d: continue
        tb,_,_=truebias(d[:-1])
        a=float(subprocess.run(['bin/host_orc',d],capture_output=True,text=True).stdout.split()[1])
        b=float(subprocess.run(['bin/host_orc',d],capture_output=True,text=True,env=dict(os.environ,ORACLE_BG=f'{tb[0]} {tb[1]} {tb[2]}')).stdout.split()[1])
        R.append((a,b)); print(s, d.split('/')[-2], f'{a:6.2f} -> {b:6.2f}', flush=True)
R=np.array(R); print('mean', R.mean(0))
