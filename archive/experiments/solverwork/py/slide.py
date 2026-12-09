# emulate the sliding-factor preconditioner: M_c = slide(M_{c-1}, H_c), reset M = H every R solves
import numpy as np, sys, glob
sys.path.insert(0,'/var/tmp/realism-94445/solverwork/py'); from load import load
from pcg import pcg, herr
def fidx(d, k): return list(range(8+9*k, 17+9*k))
def slide(Mprev, prev, d, mode, nre=2, shared=False):
    H = d['H']; n = d['n']
    ip = {s:k for k,s in enumerate(prev['ser'])}; ic = {s:k for k,s in enumerate(d['ser'])}
    removed = [k for k,s in enumerate(prev['ser']) if s not in ic]
    keep = [k for k,s in enumerate(prev['ser']) if s in ic]
    M = Mprev
    if removed:
        r = sum((fidx(prev,k) for k in removed), [])
        kk = list(range(8)) + sum((fidx(prev,k) for k in keep), [])
        if mode == 'schur':
            S = M[np.ix_(kk,kk)] - M[np.ix_(kk,r)] @ np.linalg.solve(M[np.ix_(r,r)], M[np.ix_(r,kk)])
        else:
            S = M[np.ix_(kk,kk)]
    else:
        kk = list(range(8)) + sum((fidx(prev,k) for k in keep), []); S = M[np.ix_(kk,kk)]
    Mn = H.copy()   # new frames' rows/cols from H
    ci = list(range(8)) + sum((fidx(d, ic[prev['ser'][k]]) for k in keep), [])
    Mn[np.ix_(ci,ci)] = S
    # rows/cols of the newest nre frames (and shared) from the current H
    fresh = sum((fidx(d, k) for k in range(d['nfr']-nre, d['nfr'])), []) + (list(range(8)) if shared else [])
    Mn[fresh,:] = H[fresh,:]; Mn[:,fresh] = H[:,fresh]
    return Mn
IT = [1,2,3,4,6,8]
def run(paths, R, mode):
    res = {}
    for p in paths:
        D = load(p); M = None; age = 0
        for t, d in enumerate(D):
            if M is None or age >= R or d['nfr'] < 11 or D[t-1]['nfr'] > d['nfr'] + 1:
                M = d['H'].copy(); age = 0; continue
            M = slide(M, D[t-1], d, mode, NRE, SH); age += 1
            H = d['H']; b = d['r']
            try: L = np.linalg.cholesky(M)
            except np.linalg.LinAlgError: res.setdefault('fail', []).append(age); M = d['H'].copy(); age = 0; continue
            xs = np.linalg.solve(H, b)
            X = pcg(H, b, lambda r: np.linalg.solve(L.T, np.linalg.solve(L, r)), max(IT))
            res.setdefault(min(age, 9), []).append([herr(H, X[i], xs) for i in IT])
    for k in sorted(res, key=str):
        v = np.array(res[k], dtype=object if k=='fail' else float)
        if k == 'fail': print('fails', len(v)); continue
        print('R%d %s age %-2s n=%4d'%(R, mode, k, len(v)), ' '.join('it%d %.1e/%.1e'%(i, np.median(v[:,j]), np.percentile(v[:,j],90)) for j,i in enumerate(IT)))
if __name__ == '__main__':
    R = int(sys.argv[1]); mode = sys.argv[2]; NRE = int(sys.argv[3]); SH = sys.argv[4]=='1'; sys.argv = sys.argv[2:]
    run(sys.argv[3:], R, mode)
