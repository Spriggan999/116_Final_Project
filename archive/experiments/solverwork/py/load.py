import numpy as np, sys
def load(path):
    b = open(path,'rb').read(); o = 0; out = []
    while o < len(b):
        fn, n, nfr, marg = np.frombuffer(b, np.int32, 4, o); o += 16
        ser = np.frombuffer(b, np.int32, nfr, o).copy(); o += 4*nfr
        m = n*(n+1)//2; L = np.frombuffer(b, np.float64, m, o); o += 8*m
        r = np.frombuffer(b, np.float64, n, o).copy(); o += 8*n
        H = np.zeros((n,n)); H[np.tril_indices(n)] = L; H = H + np.tril(H,-1).T
        out.append(dict(f=int(fn), n=int(n), nfr=int(nfr), marg=int(marg), ser=ser, H=H, r=r))
    return out
