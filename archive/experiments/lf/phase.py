import numpy as np, sys, glob, os
# per-phase (frame % 6) stats of fuel.npy files under DIR
d = sys.argv[1]; per = int(sys.argv[2]) if len(sys.argv) > 2 else 6
allf = []
for f in sorted(glob.glob(d + '/*/fuel.npy')):
    x = np.load(f).astype(float); allf.append(x)
    s = ' '.join(f'{int(np.max(x[1:][(np.arange(1,len(x))%per)==p])/1000):3d}/{int(np.mean(x[1:][(np.arange(1,len(x))%per)==p])/1000):3d}' for p in range(per))
    print(f'{os.path.basename(os.path.dirname(f))[:30]:30s} f0 {x[0]/1000:5.1f}k  max/mean per phase(k): {s}')
a = np.concatenate(allf)
print('ALL max', int(a.max()), 'p99', int(np.percentile(a, 99)), 'p999', int(np.percentile(a, 99.9)), 'mean', int(a.mean()), 'max excl f0', int(max(x[1:].max() for x in allf)))
