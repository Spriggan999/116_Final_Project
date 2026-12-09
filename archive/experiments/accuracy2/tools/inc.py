import sys, os, numpy as np
from pathlib import Path
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); from diag import qmat
F = Path('/tmp/learned-94445/feeds'); D = Path('res/a2dump_p0')
sets = sys.argv[1:]
rows = []
for mf in sorted(D.glob('*.mem')):
    s, f = mf.stem.split('__', 1)
    if s not in sets: continue
    n = int((F/s/f/'shape.txt').read_text().split()[0]); g = np.fromfile(F/s/f/'gt.f64').reshape(n, 7)
    M = np.fromfile(mf).reshape(-1, 5, 13); P = M[:, :, :3].mean(1); G = g[:, :3]; T = min(len(P), n)
    E = P[:T] - G[:T]; W = 20
    dE = np.linalg.norm(E[W::W] - E[:-W:W], axis=1)
    sp = np.linalg.norm(G[W::W] - G[:-W:W], axis=1)
    R = qmat(g[:T, 3:]); dR = np.einsum('nji,njk->nik', R[:-W:W], R[W::W]); ang = np.degrees(np.arccos(np.clip((np.trace(dR, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    spread = np.linalg.norm(M[:T, :, :3] - P[:T, None], axis=2).mean(1)[W::W] - np.linalg.norm(M[:T, :, :3] - P[:T, None], axis=2).mean(1)[:-W:W]
    for a, b, c, d in zip(dE, sp, ang, spread): rows.append((a, b, c, d))
r = np.array(rows); dE, sp, ang, spr = r.T
print('segments', len(r), 'sum dE^2 share of top 5%%: %.2f top 20%%: %.2f' % (np.sort(dE**2)[::-1][:len(r)//20].sum()/np.sum(dE**2), np.sort(dE**2)[::-1][:len(r)//5].sum()/np.sum(dE**2)))
print('dE / dist per 1s: median %.3f mean %.3f' % (np.median(dE/np.maximum(sp,0.05)), np.mean(dE)/np.mean(sp)))
for lo, hi in [(0, .5), (.5, 1), (1, 1.5), (1.5, 2.5), (2.5, 9)]:
    m = (sp >= lo) & (sp < hi); print(f'speed {lo}-{hi}: n {m.sum():4d} mean dE {dE[m].mean():.3f} rel {dE[m].mean()/max(sp[m].mean(),1e-3):.3f}')
for lo, hi in [(0, 10), (10, 25), (25, 45), (45, 400)]:
    m = (ang >= lo) & (ang < hi); print(f'rot {lo}-{hi} deg/s: n {m.sum():4d} mean dE {dE[m].mean():.3f} speed {sp[m].mean():.2f}')
print('corr dE vs spread-growth', np.corrcoef(dE, spr)[0, 1])
