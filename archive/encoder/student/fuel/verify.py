"""verify.py BENCH.wasm : every kernel op in wasm (official sandbox) against the PyTorch integer reference, random inputs.
Integer ops must be bit-exact; f32 ops are compared with an order-exact float32 emulation and with torch conv2d."""
import sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'quant'))
import pack, gen_bench
from harness import Bench
W = gen_bench.WOUT; R = 4


def hwc_pad(x, cpad, dtype, pad=1):
    """[1,C,H,W] -> padded HWC array with zero border and cpad channels"""
    _, c, h, w = x.shape; a = np.zeros((h + 2 * pad, w + 2 * pad, cpad), dtype)
    a[pad:pad + h, pad:pad + w, :c] = np.transpose(np.asarray(x[0]), (1, 2, 0)); return a


def check(b, c, trial):
    rng = np.random.default_rng(1000 * c['id'] + trial); op = c['op']; frame = None
    if op == 'conv':
        p, st, cin, cout = c['prec'], c['stride'], c['cin'], c['cout']
        if p == 'f':
            x = rng.normal(0, 1, (1, cin, st * R, st * W)).astype(np.float32)
            b.write(hwc_pad(x, c['cinp'], np.float32)); b.run(c['id'], R)
            got = b.read(np.float32, R * W * c['coutp']).reshape(R, W, -1)[:, :, :cout]
            xp = np.pad(x[0], ((0, 0), (1, 1), (1, 1))) if c['k'] == 3 else x[0]; k = c['k']
            acc = np.broadcast_to(c['b'].astype(np.float32)[:, None, None], (cout, R, W)).copy()
            for ky in range(k):
                for kx in range(k):
                    for ci in range(cin):
                        acc = (acc + xp[ci, ky:ky + st * R:st, kx:kx + st * W:st][None] * c['w'][:, ci, ky, kx][:, None, None]).astype(np.float32)
            ref = np.maximum(acc, 0).transpose(1, 2, 0)
            t = F.relu(F.conv2d(torch.from_numpy(x), torch.from_numpy(c['w']), torch.from_numpy(c['b']), stride=st, padding=k // 2))[0].permute(1, 2, 0).numpy()
            return float(np.abs(got - ref).max()), float(np.abs(got - t).max())
        lo_in = 0 if (p == '8' or c['in_max']) else -c['amax']
        x = rng.integers(lo_in, c['amax'] + 1, (1, cin, st * R, st * W))
        b.write(hwc_pad(x, c['cinp'], np.int16 if p == '16' else np.uint8)); b.run(c['id'], R)
        got = b.read(np.int8 if c['ot'] == 1 else np.int16, R * W * c['coutp']).reshape(R, W, -1)
        ref = pack.ref_conv(torch.from_numpy(x), c['w'], c['b'], c['shift'], st, c['ot'], c['lo'], c['hi'])[0].permute(1, 2, 0).numpy()
        pad_ok = c['coutp'] == cout or np.all(got[:, :, cout:] == np.clip((1 << (c['shift'] - 1)) >> c['shift'], max(c['lo'], 0) if c['ot'] == 0 else 0, 99999))
        return float(np.abs(got[:, :, :cout].astype(np.int64) - ref).max()) + (0 if pad_ok else 0.5), None
    if op == 'stem':
        c0, k, st, cout = c['c0'], c['k'], c['stride'], c['cout']; pad = 1 if k == 3 else 0
        x = rng.integers(0, 1021, (1, 2 * c0, st * R, st * W))
        for f in range(2): b.write(hwc_pad(x[:, f * c0:(f + 1) * c0], c['c0p'], np.int16, pad), f * (1 << 19))
        b.run(c['id'], R); got = b.read(np.int8, R * W * cout).reshape(R, W, cout)
        acc = F.conv2d(torch.from_numpy(x).double(), torch.from_numpy(c['w']).double(), torch.from_numpy(c['b']).double(), stride=st, padding=pad)
        ref = torch.floor((acc + (1 << (c['shift'] - 1))) / (1 << c['shift'])).clamp(0, 127).long()[0].permute(1, 2, 0).numpy()
        return float(np.abs(got.astype(np.int64) - ref).max()), None
    if op == 'dw':
        p, st, ch = c['prec'], c['stride'], c['c']
        if p == 'f':
            x = rng.normal(0, 1, (1, ch, st * R, st * W)).astype(np.float32)
            b.write(hwc_pad(x, ch, np.float32)); b.run(c['id'], R); got = b.read(np.float32, R * W * ch).reshape(R, W, ch)
            xp = np.pad(x[0], ((0, 0), (1, 1), (1, 1))); acc = np.broadcast_to(c['b'][:, None, None], (ch, R, W)).astype(np.float32).copy()
            for t in range(9):
                ky, kx = divmod(t, 3); acc = (acc + xp[:, ky:ky + st * R:st, kx:kx + st * W:st] * c['w'][:, 0, ky, kx][:, None, None]).astype(np.float32)
            return float(np.abs(got - np.maximum(acc, 0).transpose(1, 2, 0)).max()), None
        x = rng.integers(-c['amax'] if p == '16' else 0, c['amax'] + 1, (1, ch, st * R, st * W))
        b.write(hwc_pad(x, ch, np.int16 if p == '16' else np.uint8)); b.run(c['id'], R)
        if p == '16':
            got = b.read(np.int16, R * W * ch).reshape(R, W, ch); ref = pack.ref_dw16(torch.from_numpy(x), c['w'], c['b'], c['shl'], st, c['lo'], c['hi'])
        else:
            got = b.read(np.uint8, R * W * ch).reshape(R, W, ch); ref = pack.ref_dw8(torch.from_numpy(x), c['w'], c['b'], c['shift'], st)
        return float(np.abs(got.astype(np.int64) - ref[0].permute(1, 2, 0).numpy()).max()), None
    if op in ('maxpool', 'avgpool', 'up2n', 'up2b', 'hswish', 'add'):
        ch, tb = c['c'], c['tb']; dt = np.int16 if tb == 2 else np.uint8; lo, hi = (-4095, 4095) if tb == 2 else (0, 127)
        if op in ('maxpool', 'avgpool'):
            x = rng.integers(lo, hi + 1, (1, ch, 2 * R, 2 * W)); b.write(hwc_pad(x, ch, dt, 0)); b.run(c['id'], R)
            ref = pack.ref_maxpool2(torch.from_numpy(x)) if op == 'maxpool' else pack.ref_avgpool2(torch.from_numpy(x), tb); n = R * W * ch; shp = (R, W, ch)
        elif op == 'up2n':
            x = rng.integers(lo, hi + 1, (1, ch, R, W)); b.write(hwc_pad(x, ch, dt, 0)); b.run(c['id'], R)
            ref = pack.ref_up2_nearest(torch.from_numpy(x)); n = 4 * R * W * ch; shp = (2 * R, 2 * W, ch)
        elif op == 'up2b':
            x = rng.integers(-2047, 2048, (1, ch, R + 1, W)); xp = np.pad(np.transpose(x[0], (1, 2, 0)), ((0, 0), (1, 1), (0, 0)), mode='edge')
            b.write(xp.astype(dt)); b.run(c['id'], R)
            ref = pack.ref_up2_bilinear(torch.from_numpy(x))[:, :, 1:2 * R:2]; n = 2 * R * W * ch; shp = (R, 2 * W, ch)
        elif op == 'hswish':
            x = rng.integers(lo, hi + 1, (1, ch, R, W)); b.write(hwc_pad(x, ch, dt, 0)); b.run(c['id'], R)
            ref = pack.ref_hswish16(torch.from_numpy(x), c['s']); n = R * W * ch; shp = (R, W, ch)
        else:
            x = rng.integers(lo, hi + 1, (1, ch, R, W)); y = rng.integers(lo, hi + 1, (1, ch, R, W)); nb = W * ch * tb
            b.write(hwc_pad(x, ch, dt, 0)); b.write(hwc_pad(y, ch, dt, 0), 16 * nb); b.run(c['id'], R)
            ref = pack.ref_add(torch.from_numpy(x), torch.from_numpy(y), tb); n = R * W * ch; shp = (R, W, ch)
        got = b.read(dt, n).reshape(shp)
        return float(np.abs(got.astype(np.int64) - ref[0].permute(1, 2, 0).numpy()).max()), None
    if op == 'read':
        frame = rng.integers(0, 256, (240, 320, 3)).astype(np.uint8); rows = 240 // c['step']; n = c['n']
        b.run(c['id'], rows, frame); ref = pack.ref_read(frame, c['step'], c['chans'])
        got = b.read(np.int16, rows * n * (1 if c['chans'] == 'g' else 4)).reshape(ref.shape)
        return float(np.abs(got.astype(np.int64) - ref).max()), None
    if op == 'mix':
        n, nc = c['n'], c['nc']; x = rng.integers(0, 1021, (R, n, 4)); x[:, :, 3] = 0
        b.write(x.astype(np.int16)); b.run(c['id'], R); ref = pack.ref_mix(x, c['m'], c['bias'], c['shift'], c['hi'])
        got = b.read(np.int16, R * n * nc).reshape(R, n, nc)
        return float(np.abs(got.astype(np.int64) - ref).max()), None


def main(wasm, trials=25):
    b = Bench(wasm); bad = 0; lines = []
    # negative control: the comparison must be able to fail (reference computed with one weight changed by 1)
    c0 = dict(gen_bench.cases()[0]); c0['w'] = c0['w'].copy(); c0['w'][0, 0, 0, 0] += 1
    assert max(check(b, c0, t)[0] for t in range(5)) > 0, 'negative control did not detect a changed weight'
    print('negative control ok (a weight changed by 1 is detected)')
    for c in gen_bench.cases():
        if c['op'] == 'conv' and c['prec'] == '8' and '--norelax' in sys.argv: continue
        errs = [check(b, c, t) for t in range(trials)]
        e = max(x[0] for x in errs); e2 = max((x[1] for x in errs if x[1] is not None), default=None)
        isf = c.get('prec') == 'f'
        ok = (e == 0) if not isf else (e == 0 and (e2 is None or e2 < 1e-4))
        bad += not ok
        lines.append(f"{c['name']:34s} max|diff| {e:g}" + (f"  (vs torch conv2d {e2:.2e})" if e2 is not None else '') + ('  bit-exact' if e == 0 else '  MISMATCH'))
        print(lines[-1], flush=True)
    print(f"{len(lines)} ops x {trials} random inputs: {'ALL BIT-EXACT' if bad == 0 else str(bad) + ' FAILED'}")
    return bad


if __name__ == '__main__':
    sys.exit(1 if main(sys.argv[1]) else 0)
