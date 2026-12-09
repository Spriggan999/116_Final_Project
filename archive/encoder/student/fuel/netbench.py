"""netbench.py NAME [chans] [--plain] : generate a ladder student with random weights, build it, then in the OFFICIAL sandbox
  (1) compare every layer's output with the PyTorch integer reference on random frame pairs (bit-exact),
  (2) measure fuel: whole evaluation in one step, per layer, and the worst slice when spread over K frames.
Writes build/net_<name>[_plain].json. `viobench check` on the wasm is run too."""
import sys, json, os, subprocess
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'quant'))
import ladder, netgen
os.environ.setdefault('XDG_CACHE_HOME', '/var/tmp/realism-94445/enc/cache')
from viobench.tools.runner.sandbox import Sandbox, Limits
from viobench.tools.abi.config import default_guest_config


class Net:
    def __init__(self, wasm):
        self.sb = Sandbox(wasm, limits=Limits()); w, h = self.sb.resolution; self.sb.init(default_guest_config(width=w, height=h)); self.k = 0
        self.ex = self.sb.instance.exports(self.sb.store)

    def run(self, frame, i0, i1):
        self.k += 1; imu = np.zeros((10, 7)); imu[:, 0] = (self.k - 1) * 0.05 + np.arange(1, 11) * 0.005; imu[0, 1:4] = (i0, i1, 12345.0)
        return self.sb.step(self.k * 0.05, frame, imu).fuel

    def tensor(self, k, l):
        ptr = self.ex['dbg_tensor'](self.sb.store, k); dt = np.int16 if l['typ'] == 'i16' else np.uint8
        n = (l['h'] + 2) * (l['w'] + 2) * l['coutp'] * np.dtype(dt).itemsize
        a = np.frombuffer(bytes(self.sb.memory.read(self.sb.store, ptr, ptr + n)), dt).reshape(l['h'] + 2, l['w'] + 2, l['coutp'])
        return a


def plan_slices(costs, K):
    """costs: fuel per work item (in order). Split into K contiguous slices minimising the largest slice. -> (bounds, worst)"""
    c = np.asarray(costs, float); lo, hi = c.max(), c.sum()
    def cut(cap):
        b = [0]; s = 0.0
        for i, v in enumerate(c):
            if s + v > cap + 1e-9: b.append(i); s = 0.0
            s += v
        return b + [len(c)]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if len(cut(mid)) - 1 <= K: hi = mid
        else: lo = mid
    return cut(hi), hi


def build(name, chans, plain, seed=0, spec=None, W=None, tag=None):
    """random weights for a ladder name, or given (spec, W) (trained student: tag names the build folder)"""
    if spec is None: spec = ladder.make_spec(name, chans); W = netgen.random_weights(spec, seed)
    tag = (tag or spec['name']) + ('_plain' if plain else ''); d = ROOT / 'build' / tag; d.mkdir(parents=True, exist_ok=True)
    items = netgen.generate(spec, W, d / 'enc_net.h')
    env = dict(os.environ); flags = [f'-I{d}']
    if plain: env['NORELAX'] = '1'; flags.append('-DENC_PLAIN=1')
    subprocess.run([str(ROOT / 'kernel/build.sh'), str(d / 'net.wasm'), str(ROOT / 'kernel/net_solution.cpp')] + flags, check=True, env=env)
    return spec, W, items, d / 'net.wasm'


def main():
    name = sys.argv[1]; chans = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else 'g'; plain = '--plain' in sys.argv
    nb = [int(x.split('=')[1]) for x in sys.argv if x.startswith('--nblk=')]
    if nb: spec = ladder.make_spec(name, chans, nblk=nb[0]); spec, W, items, wasm = build(None, None, plain, spec=spec, W=netgen.random_weights(spec, 0))
    else: spec, W, items, wasm = build(name, chans, plain)
    bench(spec, W, items, wasm, plain)


def bench(spec, W, items, wasm, plain, frames=None, tag=None):
    """frames: optional list of [240,320,3] uint8 frames (consecutive) used for the exactness check instead of random ones"""
    net = Net(str(wasm)); rng = np.random.default_rng(1); tot = sum(r for _, r in items); hr = items[0][1]; fi = iter(frames) if frames is not None else None; tail_err = 0.0
    # ---- exactness: 6 random frame pairs (smooth + noise so activations are not saturated everywhere)
    worst = 0; live = []
    def rframe():
        base = rng.integers(0, 200) + 40 * np.sin(np.arange(320) / rng.uniform(5, 40))[None, :, None] + 30 * np.cos(np.arange(240) / rng.uniform(5, 40))[:, None, None]
        return np.clip(base + rng.normal(0, 25, (240, 320, 3)), 0, 255).astype(np.uint8)
    if fi is not None:
        rnd = rframe
        def rframe():
            try: return np.ascontiguousarray(next(fi))
            except StopIteration: return rnd()
    prev = rframe(); net.run(prev, 0, hr)
    for t in range(6 if frames is None else max(1, len(frames) - 1)):
        cur = rframe(); net.run(cur, 0, tot); ref = netgen.run_ref(spec, W, cur, prev)
        for k, l in enumerate(spec['layers']):
            got = net.tensor(k, l); r = ref[l['name']][0].permute(1, 2, 0).numpy()
            d = np.abs(got[1:-1, 1:-1, :l['cout']].astype(np.int64) - r).max(); worst = max(worst, int(d))
            border = np.abs(got[0]).max() + np.abs(got[-1]).max() + np.abs(got[:, 0]).max() + np.abs(got[:, -1]).max()
            assert border == 0, f"border of {l['name']} was written"
            if t == 0: live.append(float(((r > 0) & (r < 127)).mean()) if l['typ'] == 'u7' else float((np.abs(r) < 32767).mean()))
        if 'tail' in W:
            ptr = net.ex['dbg_tail'](net.sb.store); got = np.frombuffer(bytes(net.sb.memory.read(net.sb.store, ptr, ptr + 64)), np.float32)
            rt = netgen.run_tail_ref(spec, W, ref[W['tail']['src']]); tail_err = max(tail_err, float(np.abs(got[:len(rt)] - rt).max()))
        prev = cur
    print(f"{spec['name']}{' (plain SIMD)' if plain else ''}: max |wasm - PyTorch integer reference| over all {len(spec['layers'])} layers, {6 if frames is None else max(1, len(frames) - 1)} frame pairs: {worst}  ({'BIT-EXACT' if worst == 0 else 'MISMATCH'}); unsaturated fraction per layer min {min(live):.2f}")
    if 'tail' in W: print(f"  float tail (pose/gravity): max |wasm - float32 reference| = {tail_err:.2e}")
    # ---- fuel
    frame = rframe(); empty = net.run(frame, 0, 0)
    full = net.run(frame, 0, tot) - empty; assert net.run(frame, 0, tot) - empty == full
    per_layer = []; acc = 0; costs = []
    for n, r in items:
        f = net.run(frame, acc, acc + r) - empty; f1 = net.run(frame, acc, acc + 1) - empty
        per_layer.append(dict(layer=n, rows=r, fuel=f)); costs += [(f - f1) / max(r - 1, 1)] * r if r > 1 else [f]; acc += r
    out = dict(name=spec['name'], plain=plain, macs=ladder.macs(spec), weights=ladder.n_weights(spec), fuel_full=full, fuel_reader=per_layer[0]['fuel'], empty=empty,
               per_layer=per_layer, exact=worst == 0, wasm_bytes=wasm.stat().st_size, out_grid=[spec['layers'][-1]['w'], spec['layers'][-1]['h']], input=[spec['wi'], spec['hi']], slices={})
    for K in (2, 4, 8):
        b, _ = plan_slices(costs, K); meas = [net.run(frame, b[i], b[i + 1]) - empty for i in range(len(b) - 1)]
        out['slices'][K] = dict(bounds=b, fuel=meas, worst=max(meas))
    print(f"  MACs {out['macs']:,}  weights {out['weights']:,}  fuel/evaluation {full:,} ({full / out['macs']:.3f} fuel/MAC overall; reader {per_layer[0]['fuel']:,}); empty step {empty}; wasm {out['wasm_bytes'] / 1024:.0f} KiB")
    print("  worst slice: " + "  ".join(f"K={K}: {v['worst']:,}" for K, v in out['slices'].items()))
    print("  per layer: " + " ".join(f"{p['layer']}:{p['fuel']:,}" for p in per_layer))
    chk = subprocess.run([str(Path(sys.executable).parent / 'viobench'), 'check', str(wasm)], capture_output=True, text=True)
    out['check_ok'] = chk.returncode == 0 and 'check: ok' in chk.stdout; print('  viobench check:', 'ok' if out['check_ok'] else 'FAILED ' + chk.stdout[-300:] + chk.stderr[-300:])
    (ROOT / 'build' / f"net_{tag or spec['name']}{'_plain' if plain else ''}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == '__main__':
    main()
