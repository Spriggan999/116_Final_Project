import numpy as np, sys, glob
sys.path.insert(0,'/var/tmp/realism-94445/solverwork/py'); from load import load
from pcg import pcg, herr
def blocks(d): return [np.arange(8)] + [np.arange(8+9*k, 17+9*k) for k in range(d['nfr'])]
IT=[0,1,2,3,4]
def chol32(A):
    # right-looking float32 Cholesky (numpy uses double internally for float32? use explicit)
    A = A.astype(np.float32).copy(); n = A.shape[0]
    for j in range(n):
        d = A[j,j] - np.dot(A[j,:j], A[j,:j]).astype(np.float32)
        if not d > 0: return None
        A[j,j] = np.float32(np.sqrt(d))
        A[j+1:,j] = ((A[j+1:,j] - (A[j+1:,:j] @ A[j,:j]).astype(np.float32)) / A[j,j]).astype(np.float32)
    return np.tril(A)
res = {}
for p in sys.argv[1:]:
    D = load(p)
    for d in D[5::40]:
        H = d['H']; b = d['r']; n = d['n']; xs = np.linalg.solve(H, b)
        # scalings
        s = 1/np.sqrt(np.diag(H))
        Sj = np.diag(s)
        Bi = np.zeros((n,n))
        for bb in blocks(d):
            L = np.linalg.cholesky(H[np.ix_(bb,bb)]); Bi[np.ix_(bb,bb)] = np.linalg.inv(L)
        for name, S in (('jac', Sj), ('blk', Bi)):
            A = S @ H @ S.T; A = 0.5*(A+A.T)
            w = np.linalg.eigvalsh(A); res.setdefault(name+'_cond', []).append(w[-1]/w[0])
            L = chol32(A)
            if L is None: res.setdefault(name+'_fail', []).append(1); continue
            res.setdefault(name+'_fail', []).append(0)
            L = L.astype(np.float64)
            Minv = lambda r, L=L, S=S: S.T @ np.linalg.solve(L.T, np.linalg.solve(L, S @ r))
            X = pcg(H, b, Minv, max(IT)+1)
            res.setdefault(name+'_pcg', []).append([herr(H, X[i+1], xs) for i in IT])
            # plain iterative refinement
            x = Minv(b); e=[herr(H,x,xs)]
            for k in range(3): x = x + Minv(b - H@x); e.append(herr(H,x,xs))
            res.setdefault(name+'_ir', []).append(e)
for k,v in res.items():
    v = np.array(v, dtype=float)
    if v.ndim == 1: print(k, 'mean %.3g median %.3g max %.3g'%(v.mean(), np.median(v), v.max()))
    else: print(k, ' '.join('%d: med %.1e p90 %.1e max %.1e'%(j, np.median(v[:,j]), np.percentile(v[:,j],90), v[:,j].max()) for j in range(v.shape[1])))
