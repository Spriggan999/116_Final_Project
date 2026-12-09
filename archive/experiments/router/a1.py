import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
L = 's3 f40 sig08 win13 dz26 ds24 cap145 kfp025'.split()
fl = load(L)
print(len(fl), 'flights'); print(header())
e5 = evaluate(mean_fuse, fl, list(range(5)))
for k, m in enumerate(L): print(row(m, evaluate(mean_fuse, fl, [k]), fl, e5))
print(row('e5', e5, fl)); print(row('e8', evaluate(mean_fuse, fl), fl, e5))
np.save('e5_dev.npy', e5)
