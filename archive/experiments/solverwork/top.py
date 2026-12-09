import sys, numpy as np
sys.path.insert(0, '/var/tmp/lf-94445'); import fuelprof
N = {0:'pre',1:'imu',2:'q',3:'track',4:'ph0add',9:'mapsrch',5:'tq',6:'tpl',7:'det',8:'plan',10:'pred',11:'mapcr',
     20:'BASE',21:'FEAT',22:'DAMP',23:'CHOL',24:'SOLVE',25:'MBUILD',26:'MPREP',27:'MROWS',28:'MFIN',29:'BIMU',30:'MBF',31:'DROP0',32:'DROWS',33:'DFIN',-1:'out'}
fuel, segs, h = fuelprof.run(sys.argv[1], sys.argv[2], 0, True)
o = np.argsort(fuel)[::-1][:int(sys.argv[3]) if len(sys.argv) > 3 else 6]
for k in sorted(o):
    s = segs[k]; big = sorted(((v, N.get(i, i)) for i, v in s.items() if v > 15000), reverse=True)
    print(k, f'{fuel[k]:,}', ' '.join(f'{nm}:{v/1e3:.0f}k' for v, nm in big))
    print('   prev', k-1, f'{fuel[k-1]:,}', ' '.join(f'{N.get(i,i)}:{v/1e3:.0f}k' for i, v in sorted(segs[k-1].items()) if v > 15000))
