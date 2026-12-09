import sys, glob, numpy as np
from pathlib import Path
sys.argv, args = sys.argv[:1], sys.argv[1:]
exec(open('/var/tmp/realism-94445/past/tools/rotsplit.py').read().split("rmse = lambda")[0])
d = args[0]
for grp in args[1:]:
    out = []
    for f in sorted(glob.glob(f'{d}/{grp}*.npz')):
        z = np.load(f); E = z['est'][:, :3].astype(float); G = z['gt'][:, :3].astype(float)
        s, fl = Path(f).stem.split('__'); up = up_of(FEEDS / s / fl, len(G)); row = []
        for a, b in ((0, 400), (400, 800), (800, 1200), (0, 1200)):
            e = E[a:b] - E[a]; g = G[a:b] - G[a]
            U, S, Vt = np.linalg.svd(g.T @ e); D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); R = U @ D @ Vt
            rv = logm(R); t = rv - (rv @ up) * up; row.append(np.degrees(t))
        out.append(row)
    o = np.array(out)  # flights x seg x 3
    # consistency: angle between segment tilt vectors
    m = o[:, 3].mean(0); se = o[:, 3].std(0) / np.sqrt(len(o)); print(grp, "n", len(o), "mean tilt vec (deg, c0 frame)", np.round(m, 2), "se", np.round(se, 2))
