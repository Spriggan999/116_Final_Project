import sys, glob, numpy as np
for t in sys.argv[1:]:
    fs = sorted(glob.glob(f'/var/tmp/realism-94445/hik/fuel/{t}/*.npy'))
    if not fs: print(t, 'none'); continue
    a = np.concatenate([np.load(f) for f in fs])
    print(f'{t:20s} feeds {len(fs):2d} MAX {a.max()/1e3:8.1f}k p99.9 {np.percentile(a,99.9)/1e3:8.1f}k p99 {np.percentile(a,99)/1e3:8.1f}k mean {a.mean()/1e3:7.1f}k')
