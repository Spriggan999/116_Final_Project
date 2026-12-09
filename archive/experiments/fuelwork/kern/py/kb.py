"""kb.py WASM DUMP [maxmats] : per-kernel fuel on dumped systems (dense chol4r/chol_solve vs skyline build/cols/solve)"""
import sys, numpy as np, wasmtime
sys.path.insert(0, '/var/tmp/realism-94445/fuelwork/kern/py')
from spars import load
NX = 107
def inst(w):
    c = wasmtime.Config(); c.consume_fuel = True; e = wasmtime.Engine(c)
    m = wasmtime.Module(e, open(w, 'rb').read()); s = wasmtime.Store(e); s.set_wasi(wasmtime.WasiConfig())
    l = wasmtime.Linker(e); l.define_wasi()
    l.define_func('prof', 'mark', wasmtime.FuncType([wasmtime.ValType.i32()], []), lambda i: None)
    s.set_fuel(10**15); i = l.instantiate(s, m); ex = i.exports(s)
    if '_initialize' in ex: ex['_initialize'](s)
    return s, ex
def fuel(s, f, *a):
    f0 = s.get_fuel(); r = f(s, *a); return f0 - s.get_fuel(), r
def put(s, ex, A):
    n = len(A); M = np.zeros((NX, NX)); M[:n, :n] = np.tril(A)
    ex['memory'].write(s, M.tobytes(), ex['kb_hs'](s))
def setx(s, ex, b):
    ex['memory'].write(s, np.asarray(b, np.float64).tobytes(), ex['kb_x'](s))
def getx(s, ex, n):
    return np.frombuffer(ex['memory'].read(s, ex['kb_x'](s), ex['kb_x'](s) + 8 * n), np.float64).copy()
if __name__ == '__main__':
    w, dump = sys.argv[1], sys.argv[2]; mx = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    s, ex = inst(w); sky = 'kb_skb' in ex
    mats = load(dump)[:mx]; rows = []; cols = []
    rng = np.random.default_rng(0)
    for nfr, A in mats:
        nfr = int(nfr)
        n = len(A); b = rng.standard_normal(n)
        put(s, ex, A); ex['kb_set'](s, n, nfr)
        fc, ok = fuel(s, ex['kb_chol'], n); setx(s, ex, b); fs, _ = fuel(s, ex['kb_csolve'], n); xd = getx(s, ex, n)
        r = dict(n=n, nfr=nfr, chol=fc, solve=fs)
        if sky:
            put(s, ex, A); fb, _ = fuel(s, ex['kb_skb']); tot = 0; pred = 0
            for j in range(n):
                f, _ = fuel(s, ex['kb_skc'], j); tot += f; cc = ex['kb_cc'](s, j); pred += cc; cols.append((n, j, f, cc, ex['kb_cc'](s, -1), ex['kb_cc'](s, -2), ex['kb_cc'](s, -3)))
            setx(s, ex, b); fss, _ = fuel(s, ex['kb_sks']); xs = getx(s, ex, n)
            r.update(skb=fb, skcol=tot, skpred=pred, sks=fss, relerr=float(np.abs(xs - xd).max() / np.abs(xd).max()))
        rows.append(r)
    import json
    big = [r for r in rows if r['nfr'] == 11]
    for k in ['chol', 'solve', 'skb', 'skcol', 'skpred', 'sks', 'relerr']:
        if k in big[0]: v = np.array([r[k] for r in big]); print(f'{k:7s} mean {v.mean():12.4g} max {v.max():12.4g} min {v.min():12.4g}')
    np.save(dump.replace('.bin', '') + '_' + w.split('/')[-1].replace('.wasm', '') + '_cols.npy', np.array(cols))
    json.dump(rows, open(dump.replace('.bin', '') + '_' + w.split('/')[-1].replace('.wasm', '') + '.json', 'w'))
