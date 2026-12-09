"""mprof.py WASM FEED OUT.npz [--frames N]: per-frame fuel per (member, phase mark) using ens_mark(100+k) and PROF_MARK ids.
Saves fuel[F], mem[F,K] (member totals), ph[F,K,64] (phase totals per member; id 64+ folded), md5 of outputs."""
import sys, json, hashlib, numpy as np, wasmtime
from pathlib import Path
w, feed, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
NF = int(sys.argv[5]) if len(sys.argv) > 5 else 0
F, H, W, C, NI = [int(v) for v in (feed / 'shape.txt').read_text().split()]
if NF: F = min(F, NF)
cfg = (feed / 'config.json').read_bytes()
green = np.memmap(feed / 'frames.g8', dtype=np.uint8, mode='r').reshape(-1, H, W)
ft = np.fromfile(feed / 'frame_times.f64'); imu = np.fromfile(feed / 'imu.f64').reshape(-1, 7)
ec = wasmtime.Config(); ec.consume_fuel = True; eng = wasmtime.Engine(ec)
mod = wasmtime.Module(eng, Path(w).read_bytes()); st = wasmtime.Store(eng)
st.set_wasi(wasmtime.WasiConfig()); lk = wasmtime.Linker(eng); lk.define_wasi()
K = 5; S = {'m': -1, 'p': 0, 'last': 0}
mem = np.zeros((F, K), np.int64); ph = np.zeros((F, K, 64), np.int64); cur = [0]
def flush(f):
    used = S['last'] - f
    if 0 <= S['m'] < K: mem[cur[0], S['m']] += used; ph[cur[0], S['m'], S['p'] % 64] += used
    S['last'] = f
def mark(i):
    f = st.get_fuel(); flush(f)
    if i >= 199: S['m'] = -1
    elif i >= 100: S['m'] = i - 100; S['p'] = 63
    else: S['p'] = i
lk.define_func('prof', 'mark', wasmtime.FuncType([wasmtime.ValType.i32()], []), mark)
STEP = 20_000_000_000
st.set_fuel(STEP * 10); inst = lk.instantiate(st, mod); ex = inst.exports(st); m = ex['memory']
if '_initialize' in ex: ex['_initialize'](st)
p = ex['alloc'](st, len(cfg)); m.write(st, cfg, p); assert ex['init'](st, p, len(cfg)) == 0
fp = ex['alloc'](st, H * W * 3); op = ex['alloc'](st, 13 * 8); ip = ex['alloc'](st, 64 * 7 * 8)
rgb = np.zeros((H, W, 3), np.uint8); fuel = np.zeros(F, np.int64); hs = hashlib.md5()
prev = -np.inf; ws = 0
for k in range(F):
    t = ft[k]
    while ws < len(imu) and imu[ws, 0] <= prev + 1e-6: ws += 1
    we = ws
    while we < len(imu) and imu[we, 0] <= t + 1e-6: we += 1
    rgb[:, :, 1] = green[k]; m.write(st, rgb.tobytes(), fp)
    if we > ws: m.write(st, imu[ws:we].tobytes(), ip)
    st.set_fuel(STEP); S['last'] = STEP; S['m'] = -1; cur[0] = k
    r = ex['step'](st, float(t), fp, ip, we - ws, op)
    fuel[k] = STEP - st.get_fuel()
    if r != 0: print('fail', k); break
    hs.update(m.read(st, op, op + 104)); prev = t; ws = we
np.savez_compressed(out, fuel=fuel, mem=mem, ph=ph)
print(feed.name, 'max', fuel.max(), 'argmax', fuel.argmax(), 'mean', int(fuel.mean()), 'memmax', mem.max(0), 'md5', hs.hexdigest())
