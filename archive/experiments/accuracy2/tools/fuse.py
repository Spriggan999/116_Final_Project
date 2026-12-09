"""fuse.py PH : offline fusion variants from res/a2dump_pPH/*.mem -> res/fz_<var>_pPH/<tag>.json"""
import sys, json, os
from pathlib import Path
import numpy as np
sys.path.insert(0, '/var/tmp/realism-94445/accuracy2/tools'); from diag import qmat
R = Path('/var/tmp/realism-94445/accuracy2/res'); F = Path(f'/tmp/learned-{os.getuid()}/feeds')

def gt_rebased(feed, k0):
    n = int((feed / 'shape.txt').read_text().split()[0]); g = np.fromfile(feed / 'gt.f64').reshape(n, 7)
    if k0 <= 0: return g[:, :3]
    R0 = qmat(g[k0:k0 + 1, 3:])[0]; return (g[k0:, :3] - g[k0, :3]) @ R0

def variants(M):   # M: (T, K, 3) member positions (NaN for dead)
    out = {}
    mean = np.nanmean(M, 1); out['mean'] = mean
    out['median'] = np.nanmedian(M, 1)
    d = np.linalg.norm(M - mean[:, None], axis=2); d = np.where(np.isfinite(d), d, np.inf)
    for t in (1, 2):
        o = np.argsort(d, 1)[:, :M.shape[1] - t]
        out[f'trim{t}'] = np.take_along_axis(M, o[:, :, None], 1).mean(1)
    for k in range(M.shape[1]): out[f'm{k}'] = M[:, k]; out[f'x{k}'] = np.nanmean(np.delete(M, k, 1), 1)
    # soft weights from each member's running mean squared distance to the ensemble mean (EMA, tau frames)
    for tau in (20, 100, 400):
        for p_ in (1.0, 2.0):
            a = 1.0 / tau; r = np.zeros(M.shape[1]); P = np.empty_like(mean)
            for t in range(len(M)):
                dd = d[t].copy(); bad = ~np.isfinite(dd); dd[bad] = 0
                r = (1 - a) * r + a * dd * dd if t else dd * dd
                w = 1.0 / (r + 0.25 * r[~bad].mean() + 1e-6) ** (p_ / 2); w[bad] = 0
                P[t] = (w[:, None] * np.where(bad[:, None], 0, M[t])).sum(0) / w.sum()
            out[f'sw{tau}_{p_:g}'] = P
    return out

if __name__ == '__main__':
  ph = int(sys.argv[1]); D = R / f'a2dump_p{ph}'
  for mf in sorted(D.glob('*.mem')):
      tag = mf.stem; s, f = tag.split('__', 1)
      M = np.fromfile(mf).reshape(-1, 5, 13)[:, :, :3]
      G = gt_rebased(F / s / f, ph); T = min(len(G), len(M))
      for v, P in variants(M[:T]).items():
          e = np.sum((P - G[:T]) ** 2, 1); e = np.where(np.isfinite(e), e, np.sum(G[:T] ** 2, 1))
          un = float(np.sqrt(e.sum() / len(G)))
          od = R / f'fz_{v}_p{ph}'; od.mkdir(exist_ok=True); (od / f'{tag}.json').write_text(json.dumps(dict(unaligned=un)))
  print('ok')
