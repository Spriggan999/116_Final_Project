"""join.py PREFIX SBDIR [CU overrides as k=v]: per-frame estimate (host SCLOG) vs sandbox fuel."""
import sys, glob, os, numpy as np
pre, sb = sys.argv[1], sys.argv[2]
CU = dict(PH0=0, PHL=36470, MID=42600, TRACK=7290, CELL=1894, CFULL=9106, SEARCH=141750, DET=0)
for a in sys.argv[3:]:
    k, v = a.split('='); CU[k] = float(v)
rows = []
for err in sorted(glob.glob(f'/dev/shm/fw/log/{pre}_*.err')):
    name = os.path.basename(err)[len(pre)+1:-4]
    fpath = f'{sb}/{name}/fuel.npy'
    if not os.path.exists(fpath): continue
    fuel = np.load(fpath)
    plen = {}
    for line in open(err):
        p = line.split()
        if p[0] == 'PL': plen[int(p[1])] = int(p[2])
        if p[0] != 'SC': continue
        fr, ph, na, cells, mp, det, cf = map(int, p[1:8]); ch = list(map(float, p[8:]))
        rows.append((name, fr, ph, na, cells, mp, det, cf, sum(ch), fuel[fr] if fr < len(fuel) else np.nan, ch))
fx = lambda r, last: (CU['PH0'] if r[2] == 0 else (CU['PHL'] if last else CU['MID'])) + CU['TRACK']*r[3] + CU['CELL']*r[4] + CU['CFULL']*r[7] + CU['SEARCH']*r[5] + CU['DET']*r[6]
# last frame of a cycle = next frame has ph 0
out = []
for i, r in enumerate(rows):
    last = i + 1 >= len(rows) or rows[i+1][0] != r[0] or rows[i+1][2] == 0
    e = fx(r, last) + r[8]
    out.append((r[0], r[1], r[2], last, e, r[9], r[9] - e, r))
res = np.array([o[6] for o in out if np.isfinite(o[5])])
print('frames', len(res), 'resid mean %.0f sd %.0f' % (res.mean(), res.std()))
for kind in ['ph0', 'mid', 'last']:
    sel = [o for o in out if (o[2] == 0) == (kind == 'ph0') and (kind == 'ph0' or o[3] == (kind == 'last'))]
    r = np.array([o[6] for o in sel]); print(kind, len(r), 'resid mean %.0f sd %.0f' % (r.mean(), r.std()), 'fuel max %.0f' % max(o[5] for o in sel))
top = sorted(out, key=lambda o: -o[5])[:int(sys.argv[0] and 25)]
names = ['BASE','FEAT','DAMP','CHOL','SOLVE','MBUILD','MPREP','MROWS','MFIN','BIMU','MBF','DROP0','DROWS','DFIN']
for o in top:
    r = o[7]; ch = ' '.join(f'{names[k]}={v/1e3:.0f}' for k, v in enumerate(r[10]) if v)
    print(f'{o[0][:22]:22s} f{o[1]:5d} ph{o[2]} last{int(o[3])} na{r[3]} cells{r[4]} cf{r[7]} map{r[5]} est {o[4]/1e6:.3f} fuel {o[5]/1e6:.3f} res {o[6]/1e3:+.0f}k | {ch}')
