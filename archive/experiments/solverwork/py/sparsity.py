import numpy as np, sys, glob
sys.path.insert(0,'/var/tmp/realism-94445/solverwork/py'); from load import load
for p in sorted(glob.glob('/var/tmp/realism-94445/solverwork/dump/d*.bin')):
    D = load(p); full = [d for d in D if d['nfr']==11]
    z=[]; bz=[]; cond=[]; condj=[]
    # block pattern: frame blocks (9) after 8 shared
    acc = np.zeros((12,12))
    for d in full[::5]:
        H = d['H']; n = d['n']; L = np.tril(H)
        z.append((L[np.tril_indices(n)]==0).mean())
        B = np.zeros((12,12))
        idx = [list(range(0,8))]+[list(range(8+9*k,17+9*k)) for k in range(11)]
        for a in range(12):
            for c in range(12):
                B[a,c] = np.abs(H[np.ix_(idx[a],idx[c])]).max()>0
        acc += B
        w = np.linalg.eigvalsh(H); cond.append(w[-1]/w[0])
        s = 1/np.sqrt(np.diag(H)); Hj = H*s[:,None]*s[None,:]; w = np.linalg.eigvalsh(Hj); condj.append(w[-1]/w[0])
    print(p.split('/')[-1], 'solves', len(D), 'full', len(full), 'zero frac %.3f'%np.mean(z), 'cond med %.2e max %.2e'%(np.median(cond), np.max(cond)), 'jacobi-scaled cond med %.2e max %.2e'%(np.median(condj), np.max(condj)))
    print((acc/len(full[::5])).round(2))
