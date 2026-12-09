import sys, glob, numpy as np
def kabsch(E, G, scale=False, trans=False):
    if trans: me, mg = E.mean(0), G.mean(0)
    else: me = mg = np.zeros(3)
    e, g = E - me, G - mg
    U, S, Vt = np.linalg.svd(g.T @ e); D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0: D[2, 2] = -1
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (e ** 2).sum() if scale else 1.0
    return s * e @ R.T + mg
rmse = lambda a, b: float(np.sqrt(np.mean(np.sum((a - b) ** 2, 1))))
d = sys.argv[1]
for grp in sys.argv[2:]:
    rows = []
    for f in sorted(glob.glob(f'{d}/{grp}*.npz')):
        z = np.load(f); E = z['est'][:, :3].astype(float); G = z['gt'][:, :3].astype(float)
        sc = (E * G).sum() / (E * E).sum()
        rows.append([rmse(E, G), rmse(sc * E, G), kabsch(E, G) is None or rmse(kabsch(E, G), G), rmse(kabsch(E, G, True), G), rmse(kabsch(E, G, False, True), G), rmse(kabsch(E, G, True, True), G)])
    r = np.array(rows).mean(0)
    print(f'{grp:22s} n={len(rows):2d} unal {r[0]:.3f} scale {r[1]:.3f} rot {r[2]:.3f} rot+s {r[3]:.3f} SE3 {r[4]:.3f} Sim3 {r[5]:.3f}')
