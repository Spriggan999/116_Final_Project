# kb2.py WASM : per-panel fuel and mp_solve fuel for various n (dumps d0..d5)
import sys, glob, numpy as np, wasmtime
sys.path.insert(0, '/var/tmp/realism-94445/solverwork/py'); from load import load
cfg = wasmtime.Config(); cfg.consume_fuel = True; eng = wasmtime.Engine(cfg)
mod = wasmtime.Module(eng, open(sys.argv[1], 'rb').read())
st = wasmtime.Store(eng); w = wasmtime.WasiConfig(); st.set_wasi(w); lk = wasmtime.Linker(eng); lk.define_wasi()
inst = lk.instantiate(st, mod); ex = inst.exports(st); mem = ex['memory']
st.set_fuel(10**12); ex['_initialize'](st)
NX = 107
def put(d):
    n = d['n']; Hn = np.zeros((NX, NX)); Hn[:n, :n] = np.tril(d['H'])
    mem.write(st, Hn.astype('<f8').tobytes(), ex['hptr'](st)); mem.write(st, d['r'].astype('<f8').tobytes(), ex['bptr'](st))
def fuel(name, *a):
    st.set_fuel(10**12); r = ex[name](st, *a); return 10**12 - st.get_fuel(), r
P = []; S = []
for p in sorted(glob.glob('/var/tmp/realism-94445/solverwork/dump/d*.bin'))[:3]:
    D = load(p); seen = set()
    for d in D:
        n = d['n']
        if n in seen and n != 107: continue
        seen.add(n)
        put(d); fuel('reset', n); su, _ = fuel('rlsetup', n); j = 0
        while j < n:
            f, wd = fuel('rlpanel', n, j); P.append((n, j, wd, f)); j += wd
        f, _ = fuel('mpsolve', n); S.append((n, su, f))
P = np.array(P, float); S = np.array(S, float)
n, j, wd, f = P.T; m = np.maximum(n - j - wd, 0)
X = np.c_[4 * m * m, n - j, np.ones_like(n)]; c, *_ = np.linalg.lstsq(X, f, rcond=None)
res = f - X @ c
print('panel fit CU_RLK %.4f CU_RLR %.1f CU_RLC %.0f  resid sd %.0f max %.0f; total per n=107 solve:' % (c[0], c[1], c[2], res.std(), np.abs(res).max()),
      P[(P[:, 0] == 107)][:, 3].sum() / max(1, len(set(map(tuple, S[S[:, 0] == 107].tolist())))))
n, su, f = S.T
c2, *_ = np.linalg.lstsq(np.c_[n * n, np.ones_like(n)], su, rcond=None); print('setup per n^2 %.3f + %.0f' % tuple(c2))
c3, *_ = np.linalg.lstsq(np.c_[n * n, np.ones_like(n)], f, rcond=None); print('mp_solve per n^2 %.3f + %.0f   (n=107: %.0f)' % (c3[0], c3[1], c3[0] * 107 ** 2 + c3[1]))
for row in S[np.argsort(S[:, 0])][::3]: print('  n %3d setup %7.0f solve %7.0f' % tuple(row))
