# kb.py WASM [dumpfile] : fuel of each kernel on real H matrices from a dump
import sys, numpy as np, wasmtime
sys.path.insert(0, '/var/tmp/realism-94445/solverwork/py'); from load import load
D = load(sys.argv[2] if len(sys.argv) > 2 else '/var/tmp/realism-94445/solverwork/dump/d1.bin')
D = [d for d in D if d['n'] == 107][100:103]
cfg = wasmtime.Config(); cfg.consume_fuel = True; eng = wasmtime.Engine(cfg)
mod = wasmtime.Module(eng, open(sys.argv[1], 'rb').read())
st = wasmtime.Store(eng); w = wasmtime.WasiConfig(); st.set_wasi(w); lk = wasmtime.Linker(eng); lk.define_wasi()
inst = lk.instantiate(st, mod); ex = inst.exports(st); mem = ex['memory']
st.set_fuel(10**12)
if '_initialize' in ex: ex['_initialize'](st)
NX = 107
def put(d):
    n = d['n']; Hn = np.zeros((NX, NX)); Hn[:n, :n] = np.tril(d['H'])
    mem.write(st, Hn.astype('<f8').tobytes(), ex['hptr'](st)); mem.write(st, d['r'].astype('<f8').tobytes(), ex['bptr'](st))
def fuel(name, n):
    st.set_fuel(10**12); r = ex[name](st, n); return 10**12 - st.get_fuel(), r
def getb(n): return np.frombuffer(mem.read(st, ex['bptr'](st), ex['bptr'](st) + 8 * n), '<f8')
for d in D:
    n = d['n']; xs = np.linalg.solve(d['H'], d['r']); out = {}
    put(d); fuel('reset', n); out['chol64'] = fuel('chol64', n); out['solve64'] = fuel('solve64', n); e64 = getb(n).copy()
    put(d); fuel('reset', n); fuel('chol64', n); out['solvef'] = fuel('solvef', n)
    put(d); fuel('reset', n); out['mpsetup'] = fuel('mpsetup', n); out['mpchol'] = fuel('mpchol', n); out['mpprec'] = fuel('mpprec', n); out['mpmatvec'] = fuel('mpmatvec', n)
    put(d); fuel('reset', n); fuel('mpsetup', n); fuel('mpchol', n); out['mpsolve'] = fuel('mpsolve', n); emp = getb(n).copy()
    put(d); fuel('reset', n); out['rlsetup'] = fuel('rlsetup', n); out['rlchol'] = fuel('rlchol', n); out['rlsolve'] = fuel('mpsolve', n); erl = getb(n).copy()
    he = lambda x: np.sqrt((x - xs) @ d['H'] @ (x - xs) / (xs @ d['H'] @ xs))
    print(n, ' '.join(f'{k} {v[0]:,}' for k, v in out.items()), f'err64 {he(e64):.1e} errmp {he(emp):.1e} errrl {he(erl):.1e}')
