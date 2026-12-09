import numpy as np, sys, glob
sys.path.insert(0,'/var/tmp/realism-94445/solverwork/py'); from load import load
def pcg(H, b, Minv, iters):
    x = np.zeros_like(b); r = b.copy(); z = Minv(r); p = z.copy(); rz = r@z; xs=[x.copy()]
    for k in range(iters):
        Ap = H@p; a = rz/(p@Ap); x = x + a*p; r = r - a*Ap; xs.append(x.copy())
        z = Minv(r); rz2 = r@z; p = z + (rz2/rz)*p; rz = rz2
    return xs
def herr(H, x, xs):
    e = x - xs; return np.sqrt(e@H@e)/np.sqrt(xs@H@xs)
def remap(prev, cur):
    # matrix on cur's states: prev's H for frames present in both (by serial), cur's rows for new frames
    n = cur['n']; M = cur['H'].copy()
    ip = {s:k for k,s in enumerate(prev['ser'])}
    pidx = list(range(8)); cidx = list(range(8))
    for k,s in enumerate(cur['ser']):
        if s in ip: pidx += list(range(8+9*ip[s], 17+9*ip[s])); cidx += list(range(8+9*k, 17+9*k))
    M[np.ix_(cidx,cidx)] = prev['H'][np.ix_(pidx,pidx)]
    return M
IT = [1,2,3,4,6,8,12]
def run(paths, every=3):
    res = {}
    for p in paths:
        D = load(p)
        for t in range(4, len(D), every):
            d = D[t]; H = d['H']; b = d['r']; n = d['n']
            if d['nfr'] < 11: continue
            xs = np.linalg.solve(H, b)
            pre = {}
            dg = np.diag(H); pre['jacobi'] = lambda r, dg=dg: r/dg
            blocks = [np.arange(8)] + [np.arange(8+9*k, 17+9*k) for k in range(d['nfr'])]
            Bi = [np.linalg.inv(H[np.ix_(bb,bb)]) for bb in blocks]
            def bj(r, Bi=Bi, blocks=blocks):
                z = np.empty_like(r)
                for bb, B in zip(blocks, Bi): z[bb] = B@r[bb]
                return z
            pre['blockjac'] = bj
            for lag in (1,2,4):
                if t-lag >= 0 and D[t-lag]['nfr'] >= 2:
                    M = remap(D[t-lag], d)
                    try: L = np.linalg.cholesky(M)
                    except np.linalg.LinAlgError: continue
                    pre['stale%d'%lag] = lambda r, L=L: np.linalg.solve(L.T, np.linalg.solve(L, r))
            s = 1/np.sqrt(dg); Hs32 = (H*s[:,None]*s[None,:]).astype(np.float32)
            try:
                L32 = np.linalg.cholesky(Hs32).astype(np.float64)
                pre['f32chol'] = lambda r, L=L32, s=s: s*np.linalg.solve(L.T, np.linalg.solve(L, s*r))
            except np.linalg.LinAlgError: pass
            for k, M in pre.items():
                X = pcg(H, b, M, max(IT))
                res.setdefault(k, []).append([herr(H, X[i], xs) for i in IT])
    for k, v in res.items():
        v = np.array(v); print('%-9s n=%4d'%(k, len(v)), ' '.join('it%d med %.1e p90 %.1e'%(i, np.median(v[:,j]), np.percentile(v[:,j],90)) for j,i in enumerate(IT)))
if __name__ == '__main__':
    run(sys.argv[1:])
