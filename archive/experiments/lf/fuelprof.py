"""Fast fuel replay of green-only feeds through a wasm (same fuel per step as the official sandbox).
usage: fuelprof.py WASM FEED_DIR... [--frames N] [--out DIR] [--marks]
--marks: the wasm imports prof.mark(i32); fuel between consecutive marks is attributed to the previous mark id.
Prints per-feed max / p99 / mean fuel and argmax frame; with --marks, per-mark max and mean (per frame sums).
"""
import argparse, json, os, sys, hashlib
from pathlib import Path
import numpy as np
import wasmtime

STEP_FUEL = 20_000_000_000


def run(wasm, feed, nframes, marks):
    feed = Path(feed)
    F, H, W, C, NI = [int(v) for v in (feed / 'shape.txt').read_text().split()]
    if nframes: F = min(F, nframes)
    cfg = (feed / 'config.json').read_bytes()
    green = np.memmap(feed / 'frames.g8', dtype=np.uint8, mode='r').reshape(-1, H, W)
    ft = np.fromfile(feed / 'frame_times.f64'); imu = np.fromfile(feed / 'imu.f64').reshape(-1, 7)
    cfgd = json.loads(cfg)
    eng_cfg = wasmtime.Config(); eng_cfg.consume_fuel = True
    engine = wasmtime.Engine(eng_cfg)
    module = wasmtime.Module(engine, Path(wasm).read_bytes())
    store = wasmtime.Store(engine)
    wasi = wasmtime.WasiConfig(); store.set_wasi(wasi)
    linker = wasmtime.Linker(engine); linker.define_wasi()
    seg = {}
    state = {'id': -1, 'last': 0}
    if marks:
        def mark(i):
            f = store.get_fuel()
            used = state['last'] - f
            seg[state['id']] = seg.get(state['id'], 0) + used
            state['id'] = i; state['last'] = f
        linker.define_func('prof', 'mark', wasmtime.FuncType([wasmtime.ValType.i32()], []), mark)
    store.set_fuel(STEP_FUEL * 10)
    inst = linker.instantiate(store, module)
    ex = inst.exports(store)
    mem = ex['memory']
    if '_initialize' in ex: ex['_initialize'](store)
    alloc = ex['alloc']
    p = alloc(store, len(cfg)); mem.write(store, cfg, p)
    assert ex['init'](store, p, len(cfg)) == 0
    fp = alloc(store, H * W * 3); op = alloc(store, 13 * 8); ip = alloc(store, 64 * 7 * 8)
    rgb = np.zeros((H, W, 3), np.uint8)
    fuel = np.zeros(F, np.int64)
    segs = []; outs = []
    prev = -np.inf; ws = 0
    for k in range(F):
        t = ft[k]
        while ws < len(imu) and imu[ws, 0] <= prev + 1e-6: ws += 1
        we = ws
        while we < len(imu) and imu[we, 0] <= t + 1e-6: we += 1
        rgb[:, :, 1] = green[k]
        mem.write(store, rgb.tobytes(), fp)
        if we > ws: mem.write(store, imu[ws:we].tobytes(), ip)
        store.set_fuel(STEP_FUEL)
        state['id'] = -1; state['last'] = STEP_FUEL; seg.clear()
        st = ex['step'](store, float(t), fp, ip, we - ws, op)
        left = store.get_fuel()
        fuel[k] = STEP_FUEL - left
        if marks:
            seg[state['id']] = seg.get(state['id'], 0) + state['last'] - left
            segs.append(dict(seg))
        if st != 0: print('step failed', feed, k); break
        outs.append(mem.read(store, op, op + 13 * 8))
        prev = t; ws = we
    return fuel, segs, hashlib.md5(b''.join(outs)).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('wasm'); ap.add_argument('feeds', nargs='+')
    ap.add_argument('--frames', type=int, default=0); ap.add_argument('--out'); ap.add_argument('--marks', action='store_true')
    ap.add_argument('--per', type=int, default=6)
    a = ap.parse_args()
    allmax = 0; allf = []; H = hashlib.md5()
    agg = {}
    for fd in a.feeds:
        fuel, segs, hh = run(a.wasm, fd, a.frames, a.marks)
        H.update(hh.encode())
        allf.append(fuel); allmax = max(allmax, fuel.max())
        ph = ' '.join(f'{fuel[1:][(np.arange(1, len(fuel)) % a.per) == q].max() / 1000:5.1f}' for q in range(a.per))
        print(f'{Path(fd).name[:34]:34s} max {fuel.max():7,d} (frame {int(fuel.argmax())})  p99 {np.percentile(fuel, 99):8,.0f}  mean {fuel.mean():7,.0f}  phase max(k) {ph}', flush=True)
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
            np.save(Path(a.out) / (Path(fd).name + '.npy'), fuel)
        for k, s in enumerate(segs):
            ph = k % a.per if k else -1
            for m, v in s.items():
                key = (ph, m); e = agg.setdefault(key, [0, 0, 0]); e[0] = max(e[0], v); e[1] += v; e[2] += 1
    a_ = np.concatenate(allf)
    print(f'ALL max {allmax:,d}  p99 {np.percentile(a_, 99):,.0f}  p999 {np.percentile(a_, 99.9):,.0f}  mean {a_.mean():,.0f}  max excl frame0 {max(f[1:].max() for f in allf):,d}  outhash {H.hexdigest()[:12]}')
    if agg:
        for key in sorted(agg):
            e = agg[key]
            print(f'phase {key[0]:2d} mark {key[1]:3d}: max {e[0]:8,d} mean {e[1] / e[2]:9,.0f} n {e[2]}')


if __name__ == '__main__':
    main()
