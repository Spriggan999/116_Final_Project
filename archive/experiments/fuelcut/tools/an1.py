import numpy as np, glob, sys
for f in sorted(glob.glob('prof/*.npz')):
    if f.endswith('t.npz'): continue
    d = np.load(f); fu, me, ph = d['fuel'], d['mem'], d['ph']
    ov = fu - me.sum(1)
    k = fu.argmax()
    C = np.corrcoef(me[50:].T)
    print(f.split('/')[-1][:28], 'max %.3fM mean %.3fM | member mean %s | ov max %d | corr mean %.2f' % (fu.max()/1e6, fu.mean()/1e6, (me[50:].mean(0)/1e3).astype(int), ov.max(), C[np.triu_indices(5,1)].mean()))
    print('   at argmax members', (me[k]/1e3).astype(int), ' p99 members', (np.percentile(me[50:],99,axis=0)/1e3).astype(int))
