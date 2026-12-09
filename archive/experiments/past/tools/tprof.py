import sys, glob, numpy as np
d = sys.argv[1]
for grp in sys.argv[2:]:
    errs = []; fix = {T: [] for T in (2, 5, 10, 20)}; base = []
    for f in sorted(glob.glob(f'{d}/{grp}*.npz')):
        z = np.load(f); E = z['est'][:, :3].astype(float); G = z['gt'][:, :3].astype(float)
        e = np.linalg.norm(E - G, axis=1); errs.append([e[min(int(t * 20), len(e) - 1)] for t in (1, 2, 5, 10, 20, 30, 45, 59)])
        base.append(np.sqrt(np.mean(e ** 2)))
        for T in fix:
            k = T * 20; E2 = E.copy(); E2[k:] -= (E[k] - G[k]); E2[:k] = G[:k]; fix[T].append(np.sqrt(np.mean(np.sum((E2 - G) ** 2, 1))))
    print(f'{grp:22s} err@1,2,5,10,20,30,45,59s', np.round(np.mean(errs, 0), 3), 'unal', round(np.mean(base), 3), 'offset-fixed at T=2/5/10/20:', [round(np.mean(v), 3) for v in fix.values()])
