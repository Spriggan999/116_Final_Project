# fp1.py WASM OUTDIR FEED : per-frame fuel (fuelprof replay = sandbox fuel) -> OUTDIR/<set>__<flight>.npy
import sys, os, numpy as np
sys.path.insert(0, '/var/tmp/lf-94445'); import fuelprof
w, o, fd = sys.argv[1:4]; fd = fd.rstrip('/'); n = os.path.basename(os.path.dirname(fd)) + '__' + os.path.basename(fd); p = f'{o}/{n}.npy'
if not os.path.exists(p):
    fuel, _, _ = fuelprof.run(w, fd, 0, False); os.makedirs(o, exist_ok=True); np.save(p + '.tmp.npy', fuel); os.rename(p + '.tmp.npy', p)
f = np.load(p); print(n, 'max %d p99 %d mean %d argmax %d' % (f.max(), np.percentile(f, 99), f.mean(), f.argmax()))
