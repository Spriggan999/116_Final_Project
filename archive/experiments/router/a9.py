# is a member's relative advantage in a regime reproducible across independent flight sets? (routing needs that)
import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
P = [l.split('|')[0] for l in open('pool.txt') if '|' in l]
P = [m for m in P if (E / m).exists() and len(list((E / m).iterdir())) >= 156]
fl = load(P); print(len(P), 'members', len(fl), 'flights')
V = np.array([[ate(f.X[:, k], f.gt) for k in range(len(P))] for f in fl])   # flights x members
lv = np.log(V); lv -= lv.mean(1, keepdims=True)            # member advantage per flight (log, relative to flight mean)
g = np.array([f.grp for f in fl]); sp = np.array([np.median(f.S[:, :, 0]) for f in fl])
def adv(mask): return lv[mask].mean(0)
big_s3 = adv(np.isin(g, ['s3-warehouse-dev', 's3-forest-dev'])) - adv(g == 's3-dev')
big_rd = adv(np.isin(g, ['rd-warehouse', 'rd-forest'])) - adv(g == 'rd-room')
print('big-scene advantage corr (s3 vs rd): %.2f' % np.corrcoef(big_s3, big_rd)[0, 1])
slow = sp < 0.45
a = adv(slow & np.isin(g, ['rd-room'])) - adv(~slow & np.isin(g, ['rd-room'])); b = adv(slow & np.isin(g, ['rd-warehouse', 'rd-forest'])) - adv(~slow & np.isin(g, ['rd-warehouse', 'rd-forest']))
print('slow advantage corr (rd rooms vs rd big): %.2f' % np.corrcoef(a, b)[0, 1], 'n slow', slow.sum())
# split-half overall member quality
h = np.arange(len(fl)) % 2 == 0
print('overall quality corr (even vs odd flights): %.2f' % np.corrcoef(adv(h), adv(~h))[0, 1])
for nm, x, y in [('big', big_s3, big_rd), ('slow', a, b)]:
    o = np.argsort(x)[:5]; print(nm, 'top5 in first set:', [P[i] for i in o], 'their adv in second set: %.3f vs all %.3f' % (y[o].mean(), y.mean()))
