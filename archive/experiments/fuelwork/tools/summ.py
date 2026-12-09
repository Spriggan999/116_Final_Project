import sys, glob, json, os, numpy as np
W = '/var/tmp/realism-94445/fuelwork'
for tag in sys.argv[1:]:
    allf = []; rows = []
    for d in sorted(glob.glob(f'{W}/sb/{tag}/*/fuel.npy')):
        f = np.load(d); allf.append(f); n = d.split('/')[-2]
        rows.append((n, f.max(), int(f.argmax()), np.percentile(f, 99), f.mean()))
    a = np.concatenate(allf)
    for r in rows: print(f'{r[0][:36]:36s} max {r[1]:>10,.0f} (f{r[2]})  p99 {r[3]:>10,.0f}  mean {r[4]:>10,.0f}')
    print(f'{tag}: n={len(rows)} MAX {a.max():,.0f}  p99.9 {np.percentile(a, 99.9):,.0f}  p99 {np.percentile(a, 99):,.0f}  mean {a.mean():,.0f}  >1.6M {(a > 1.6e6).sum()}')
