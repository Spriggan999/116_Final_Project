import numpy as np, glob, sys, collections
def rows(pattern):
    out=collections.defaultdict(list)
    for f in sorted(glob.glob(pattern)):
        d=np.load(f); p=d['gt'][:,:3].astype(np.float64); v=np.linalg.norm(np.diff(p,axis=0),axis=1)*20
        key=(str(d['tier']), 'P' if 'ProcTHOR' in str(d['scene']) else str(d['scene']).split('-')[0])
        out[key].append((np.sqrt((v**2).mean()), v.sum()/20/(len(p)/20/60)))
    for k,v in sorted(out.items()):
        a=np.array(v); print(f'{k[1]:12s} {k[0]:7s} n={len(a):4d} rms speed {a[:,0].mean():.2f} [{a[:,0].min():.2f},{a[:,0].max():.2f}]  m/min {a[:,1].mean():5.1f} [{a[:,1].min():.0f},{a[:,1].max():.0f}]')
rows(sys.argv[1])
