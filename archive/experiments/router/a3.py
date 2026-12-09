import sys, numpy as np; sys.path.insert(0, '/var/tmp/realism-94445/router'); from ana import *
P = 's3 f40 sig08 win13 dz26 ds24 cap145 kfp025'.split()
fl = load(P)
def consist(lag, tau, mode='vel', pw=2):
    def f(X, S):
        n, K, _ = X.shape; Xz = np.nan_to_num(X)
        m = Xz.mean(1)
        if mode == 'vel':
            D = np.zeros_like(Xz); D[lag:] = Xz[lag:] - Xz[:-lag]; Dm = D.mean(1, keepdims=True)
            e = ((D - Dm) ** 2).sum(2)          # n K
        else:
            e = ((Xz - m[:, None]) ** 2).sum(2)
        # EMA of e over tau frames (causal)
        a = 1.0 / tau; E = np.zeros_like(e); acc = e[0]
        for i in range(n): acc = acc + a * (e[i] - acc); E[i] = acc
        Em = E.mean(1, keepdims=True) + 1e-9
        W = 1.0 / (1.0 + (E / Em) ** (pw / 2))
        return wmean(X, W)
    return f
for idx, nm in [(list(range(5)), 'e5'), (list(range(8)), 'e8')]:
    ref = evaluate(mean_fuse, fl, idx); print(header()); print(row(nm, ref, fl))
    for mode in ['vel', 'pos']:
        for lag in ([20, 60] if mode == 'vel' else [1]):
            for tau in [20, 100, 400]:
                for pw in [2, 4]:
                    print(row(f'{nm} {mode} l{lag} t{tau} p{pw}', evaluate(consist(lag, tau, mode, pw), fl, idx), fl, ref))
