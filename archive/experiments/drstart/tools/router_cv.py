"""router_cv.py VAR: leave-one-recording-out CV of tiny routers on router_rows.json. Score = per-recording mean (pooled draws),
paired over recordings per suite/group, % vs C."""
import sys, json, numpy as np
rows = json.load(open('/var/tmp/realism-94445/drstart/res/router_rows.json'))
VAR = sys.argv[1]; FN = ['nu', 'cosF', 'spd', 'jit', 'gyr']
X = np.array([[r['f'][k] for k in FN] for r in rows]); B = np.array([r['ben'][VAR] for r in rows]); M = np.array([bool(r['mov']) for r in rows], dtype=bool)
recs = np.array([r['rec'] for r in rows]); U = sorted(set(recs))

def fit_stump(idx):
    best = (0.0, None)   # (total benefit, rule); rule = (feature, thr, sign): on if sign*(x - thr) > 0
    for j in range(len(FN)):
        xs = np.unique(np.quantile(X[idx, j], np.linspace(0.05, 0.95, 19)))
        for t in xs:
            for sg in (1, -1):
                on = idx[(sg * (X[idx, j] - t) > 0) & M[idx]]
                tot = B[on].sum()
                if tot < best[0]: best = (tot, (j, t, sg))
    return best[1]
def fit_stump2(idx):   # AND of two stumps (greedy: best stump, then best second stump within it)
    r1 = fit_stump(idx)
    if r1 is None: return None
    j, t, sg = r1; sub = idx[sg * (X[idx, j] - t) > 0]
    r2 = fit_stump(sub); return (r1, r2)
def fit_logit(idx, lam=1.0):
    idx = idx[M[idx]]; mu = X[idx].mean(0); sd = X[idx].std(0) + 1e-9; Z = (X[idx] - mu) / sd
    y = (B[idx] < 0).astype(float); w = np.abs(B[idx]) + 1e-6; w = w / w.mean()
    th = np.zeros(len(FN) + 1); A = np.c_[np.ones(len(Z)), Z]
    for _ in range(50):   # Newton, L2
        p = 1 / (1 + np.exp(-A @ th)); g = A.T @ (w * (p - y)) + lam * np.r_[0, th[1:]]
        H = (A * (w * p * (1 - p))[:, None]).T @ A + lam * np.diag(np.r_[0, np.ones(len(FN))])
        th -= np.linalg.solve(H, g)
    return (mu, sd, th)
def apply(model, kind, i):
    if not M[i] or model is None: return False
    if kind == 'stump': j, t, sg = model; return sg * (X[i, j] - t) > 0
    if kind == 'stump2':
        r1, r2 = model; ok = apply(r1, 'stump', i)
        return ok and (r2 is None or apply(r2, 'stump', i))
    if kind == 'logit': mu, sd, th = model; return th[0] + ((X[i] - mu) / sd) @ th[1:] > 0
    if kind == 'all': return True
    if kind == 'nu15': return X[i, 0] < 15

def score(on, label):
    out = []
    for s in ['rsel2', 'rdev2']:
        for g in ['mov', 'sta', 'ALL']:
            ks = sorted(set((r['rec'], r['group']) for r in rows if r['suite'] == s and (g == 'ALL' or r['group'] == g)))
            if not ks: continue
            b = []; c = []
            for k in ks:
                ii = [i for i, r in enumerate(rows) if r['suite'] == s and (r['rec'], r['group']) == k]
                b.append(np.mean([rows[i]['un'] for i in ii])); c.append(np.mean([rows[i]['un'] + (B[i] if on[i] else 0) for i in ii]))
            b = np.array(b); d = np.array(c) - b; se = d.std(ddof=1) / np.sqrt(len(d))
            out.append(f'{s}-{g} {100*d.mean()/b.mean():+.1f}({100*se/b.mean():.1f}) {int((d<0).sum())}/{len(d)}')
    print(f'{label:22s} on {on.sum():4d}/{M.sum()} | ' + ' | '.join(out), flush=True)

score(M.copy(), f'{VAR} always(MOV)')
score(M & (X[:, 0] < 15), f'{VAR} nu<15 (fixed)')
oracle = M & (B < 0); score(oracle, f'{VAR} ORACLE per-run')
for kind, fit in [('stump', fit_stump), ('stump2', fit_stump2), ('logit', fit_logit)]:
    on = np.zeros(len(rows), bool); rules = []
    for u in U:
        tr = np.where(recs != u)[0]; te = np.where(recs == u)[0]
        m = fit(tr); rules.append(m)
        for i in te: on[i] = apply(m, kind, i)
    score(on, f'{VAR} CV-{kind}')
    if kind != 'logit':
        from collections import Counter
        desc = lambda m: f'{FN[m[0]]}{">" if m[2] > 0 else "<"}{m[1]:.2f}' if m else 'none'
        print('   fold rules:', Counter((desc(m) if kind == 'stump' else (desc(m[0]) + '&' + desc(m[1])) if m else 'none') for m in rules).most_common(4))
    else:
        th = np.array([m[2] for m in rules]); print('   logit coef mean', dict(zip(['b'] + FN, np.round(th.mean(0), 2))), 'sd', np.round(th.std(0), 2))
