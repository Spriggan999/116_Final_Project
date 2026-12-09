import sys, glob, os, numpy as np
for tag in sys.argv[1:]:
    fs=sorted(glob.glob(f'/var/tmp/realism-94445/fuelwork/kern/fuel/{tag}/*.npy')); a=[np.load(f)[1:] for f in fs]; f=np.concatenate(a)
    print(f'{tag:10s} n={len(fs)} MAX {f.max()/1e3:7.1f}k p99.9 {np.percentile(f,99.9)/1e3:7.1f}k p99 {np.percentile(f,99)/1e3:7.1f}k mean {f.mean()/1e3:7.1f}k  per-feed max: '+' '.join(f'{x.max()/1e3:.0f}' for x in a))
