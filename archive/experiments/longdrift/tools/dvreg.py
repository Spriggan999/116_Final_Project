"""dvreg.py EST_DIR: explain the vertical error dv(t) = (E-G).up by (a) path length s(t) [internal drift ~ delta x path],
(b) GT displacement G(t) [constant frame rotation], (c) both. Prints R^2 and slope (cm per m path) + 3-D rotation-only fit."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); import diag
d = Path(sys.argv[1])
print(f"{'run':30s}  dvrms  R2path cm/m  R2disp  R2both  | rotfit deg  unal->rotonly->rot+lin(path)")
for f in sorted(d.glob('*.f64')):
    parts = f.stem.split('__'); feed = diag.FEEDS[parts[0]] / parts[1]
    n, gt, imu, ft, Rci, cfg = diag.load(feed); est = np.fromfile(f).reshape(n, 13)
    R = diag.q2m(gt[:, 3:]); Rg = np.einsum('ji,njk->nik', R[0], R)
    idx = np.clip(np.searchsorted(imu[:, 0], ft), 0, len(imu) - 1)
    up = np.einsum('nij,jk,nk->ni', Rg, Rci, imu[idx, 1:4]).mean(0); up /= np.linalg.norm(up)
    G = (gt[:, :3] - gt[0, :3]) @ R[0]; E = est[:, :3]; dv = (E - G) @ up
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(G, axis=0), axis=1))])
    Gh = G - np.outer(G @ up, up)
    def r2(A):
        c = np.linalg.lstsq(A, dv, rcond=None)[0]; return 1 - ((dv - A @ c) ** 2).sum() / (dv ** 2).sum(), c
    a, ca = r2(s[:, None]); b, _ = r2(Gh); c, _ = r2(np.column_stack([s, Gh]))
    # rotation-only fit (Kabsch about origin)
    U, S, Vt = np.linalg.svd(G.T @ E); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); Ro = U @ D @ Vt
    ang = np.degrees(np.arccos(np.clip((np.trace(Ro) - 1) / 2, -1, 1)))
    rm = lambda X: np.sqrt(((X - G) ** 2).sum(1).mean())
    print(f'{parts[1][:30]:30s} {np.sqrt((dv**2).mean()):6.2f} {a:6.2f} {100*ca[0]:5.2f} {b:7.2f} {c:7.2f}  | {ang:6.2f}   {rm(E):5.2f} -> {rm(E @ Ro.T):5.2f}')
