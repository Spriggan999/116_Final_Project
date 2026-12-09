"""Benchmark / verification cases for enc_kernel.h. `python gen_bench.py OUTDIR` writes bench_cases.h (weights + one function per
case). measure.py and verify.py import cases() to get the same (seeded) weights, shapes and MAC counts."""
import sys, zlib
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh: numpy < 2.3 corrupts large arrays here"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'quant'))
import pack

WOUT = 40          # output pixels per row for layer ops
AMAX16 = 4095      # int16 activations used in the tests (12 bit)
C8 = lambda n: pack.ceil_to(n, 8)
C16 = lambda n: pack.ceil_to(n, 16)


def conv_case(kind, cin, cout, k, stride=1, ot=None, const=True, in_max=None):
    """kind A16 B16 A8 B8 Bf"""
    prec = '16' if kind in ('A16', 'B16') else ('8' if '8' in kind else 'f')
    if ot is None: ot = 1 if prec == '8' else 0
    name = f"conv{k}x{k}_{kind}_{cin}to{cout}" + (f"_s{stride}" if stride > 1 else '') + ('_o8' if (ot == 1 and prec == '16') else '') + ('_o16' if (ot == 0 and prec == '8') else '') + ('' if const else '_memw')
    return dict(name=name, op='conv', kind=kind, prec=prec, cin=cin, cout=cout, k=k, stride=stride, ot=ot, const=const, in_max=in_max)


CASES = [
    # ---- int16
    conv_case('A16', 16, 16, 3), conv_case('A16', 32, 32, 3), conv_case('A16', 64, 64, 3), conv_case('A16', 16, 32, 3, stride=2),
    conv_case('A16', 32, 32, 3, const=False),
    conv_case('B16', 16, 16, 3), conv_case('B16', 32, 32, 3),
    conv_case('B16', 16, 16, 1), conv_case('B16', 32, 32, 1), conv_case('B16', 64, 64, 1), conv_case('B16', 32, 64, 1), conv_case('B16', 64, 8, 1),
    conv_case('A16', 32, 32, 1), conv_case('B16', 32, 32, 1, const=False),
    conv_case('B16', 1, 8, 3, stride=2, in_max=1020), conv_case('B16', 1, 16, 3, stride=2, in_max=1020), conv_case('B16', 2, 16, 3, stride=2, in_max=1020),
    conv_case('B16', 3, 8, 3, stride=2, in_max=1020), conv_case('B16', 3, 16, 3, stride=2, in_max=1020), conv_case('B16', 1, 16, 3, stride=2, ot=1, in_max=1020),
    conv_case('B16', 3, 16, 3, stride=2, ot=1, in_max=1020),
    dict(name='dw3x3_16_c16', op='dw', prec='16', c=16, stride=1, shl=0), dict(name='dw3x3_16_c32', op='dw', prec='16', c=32, stride=1, shl=1),
    dict(name='dw3x3_16_c64', op='dw', prec='16', c=64, stride=1, shl=0), dict(name='dw3x3_16_c32_s2', op='dw', prec='16', c=32, stride=2, shl=0),
    # ---- int8 relaxed
    conv_case('A8', 16, 16, 3), conv_case('A8', 32, 32, 3), conv_case('A8', 64, 64, 3), conv_case('A8', 32, 32, 3, const=False),
    conv_case('B8', 16, 16, 3), conv_case('B8', 32, 32, 3), conv_case('B8', 16, 32, 3, stride=2),
    conv_case('B8', 16, 16, 1), conv_case('B8', 32, 32, 1), conv_case('B8', 64, 64, 1), conv_case('B8', 32, 64, 1), conv_case('B8', 64, 16, 1, ot=0),
    conv_case('A8', 32, 32, 1), conv_case('B8', 32, 32, 1, const=False),
    dict(name='dw3x3_8_c16', op='dw', prec='8', c=16, stride=1), dict(name='dw3x3_8_c32', op='dw', prec='8', c=32, stride=1),
    dict(name='dw3x3_8_c64', op='dw', prec='8', c=64, stride=1), dict(name='dw3x3_8_c32_s2', op='dw', prec='8', c=32, stride=2),
    conv_case('B8p', 32, 32, 1), conv_case('B8p', 64, 64, 1), conv_case('B8p', 32, 32, 3), conv_case('B8p', 64, 16, 1, ot=0),
    # ---- stems over two stacked frames (each frame its own buffer); c0 = channels per frame (3 = RGB stored as RGB0)
    dict(name='stem_k2s2_2x1to16', op='stem', c0=1, k=2, stride=2, cout=16), dict(name='stem_k3s2_2x1to16', op='stem', c0=1, k=3, stride=2, cout=16),
    dict(name='stem_k4s4_2x1to16', op='stem', c0=1, k=4, stride=4, cout=16), dict(name='stem_k4s4_2x1to32', op='stem', c0=1, k=4, stride=4, cout=32),
    dict(name='stem_k2s2_2x3to16', op='stem', c0=3, k=2, stride=2, cout=16), dict(name='stem_k3s2_2x3to16', op='stem', c0=3, k=3, stride=2, cout=16),
    dict(name='stem_k4s4_2x3to16', op='stem', c0=3, k=4, stride=4, cout=16), dict(name='stem_k2s2_2x2to16', op='stem', c0=2, k=2, stride=2, cout=16),
    dict(name='stem_k4s4_2x2to16', op='stem', c0=2, k=4, stride=4, cout=16),
    # ---- f32
    conv_case('Bf', 16, 16, 1), conv_case('Bf', 32, 32, 1), conv_case('Bf', 16, 16, 3), conv_case('Bf', 1, 16, 3, stride=2),
    dict(name='dw3x3_f_c32', op='dw', prec='f', c=32, stride=1),
    # ---- misc
    dict(name='maxpool2_16_c16', op='maxpool', tb=2, c=16), dict(name='maxpool2_8_c32', op='maxpool', tb=1, c=32),
    dict(name='avgpool2_16_c16', op='avgpool', tb=2, c=16), dict(name='avgpool2_8_c32', op='avgpool', tb=1, c=32),
    dict(name='up2_nearest_16_c16', op='up2n', tb=2, c=16), dict(name='up2_nearest_8_c32', op='up2n', tb=1, c=32),
    dict(name='up2_bilinear_16_c16', op='up2b', tb=2, c=16),
    dict(name='hswish_16_c16', op='hswish', tb=2, c=16, s=256), dict(name='add_16_c16', op='add', tb=2, c=16), dict(name='add_8_c32', op='add', tb=1, c=32),
    # ---- input readers (from the 320x240 RGB frame) and colour mix
    dict(name='read_green_160', op='read', chans='g', step=2), dict(name='read_green_80', op='read', chans='g', step=4),
    dict(name='read_rgb_160', op='read', chans='rgb0', step=2), dict(name='read_rgb_80', op='read', chans='rgb0', step=4),
    dict(name='mix3to1_160', op='mix', nc=1, n=160), dict(name='mix3to2_160', op='mix', nc=2, n=160),
]


def cases():
    out = []
    for idx, c in enumerate(CASES):
        c = dict(c); c['id'] = idx + 1
        rng = np.random.default_rng(zlib.crc32(c['name'].encode()))
        if c['op'] == 'conv':
            p = c['prec']; cin, cout, k = c['cin'], c['cout'], c['k']; n = cin * k * k
            cinp = 4 if cin == 3 else (cin if cin < 8 else (C16(cin) if p == '8' else (C8(cin) if p == '16' else pack.ceil_to(cin, 4))))
            coutp = C16(cout) if c['ot'] == 1 else (C8(cout) if p != 'f' else pack.ceil_to(cout, 4))
            c.update(cinp=cinp, coutp=coutp)
            if p == '16':
                amax = c['in_max'] or AMAX16
                wmax = int(min(2047, (2 ** 31 - 2 ** 24) // (amax * n)))
                w = rng.integers(-wmax, wmax + 1, (cout, cin, k, k)); b = rng.integers(-2 ** 20, 2 ** 20, cout)
                std = wmax * amax * np.sqrt(n) / 3.0
                c['shift'] = int(max(1, np.ceil(np.log2(std / (40 if c['ot'] == 1 else 1500)))))
                c.update(amax=amax, lo=0 if idx % 2 == 0 else -AMAX16, hi=AMAX16)
            elif p == '8':
                w = rng.integers(-127, 128, (cout, cin, k, k)); b = rng.integers(-2 ** 12, 2 ** 12, cout)
                std = 127 * 127 * np.sqrt(n) / 3.0
                c['shift'] = int(max(1, np.ceil(np.log2(std / (40 if c['ot'] == 1 else 1500)))))
                c.update(amax=127, lo=-AMAX16, hi=AMAX16)
            else:
                w = rng.normal(0, 1 / np.sqrt(n), (cout, cin, k, k)).astype(np.float32); b = rng.normal(0, 0.1, cout).astype(np.float32)
                c.update(amax=1.0, shift=0, lo=0, hi=0)
            c.update(w=w, b=b, macs_row=WOUT * cout * cin * k * k, outs_row=WOUT * cout)
        elif c['op'] == 'stem':
            c0, k, cout = c['c0'], c['k'], c['cout']; n = 2 * c0 * k * k
            wmax = int(min(2047, (2 ** 31 - 2 ** 24) // (1020 * n)))
            w = rng.integers(-wmax, wmax + 1, (cout, 2 * c0, k, k)); b = rng.integers(-2 ** 20, 2 ** 20, cout)
            c.update(w=w, b=b, c0p=4 if c0 == 3 else c0, shift=int(np.ceil(np.log2(wmax * 1020 * np.sqrt(n) / 3.0 / 40))), macs_row=WOUT * cout * n, outs_row=WOUT * cout, prec='16')
        elif c['op'] == 'dw':
            ch = c['c']; p = c['prec']
            if p == '16':
                wm = 8000 if c['shl'] else 20000
                c.update(w=rng.integers(-wm, wm + 1, (ch, 1, 3, 3)), b=rng.integers(-500, 501, ch), amax=AMAX16, lo=0 if idx % 2 else -AMAX16, hi=AMAX16)
            elif p == '8':
                c.update(w=rng.integers(-27, 28, (ch, 1, 3, 3)), b=rng.integers(-200, 201, ch), amax=127, shift=5)
            else:
                c.update(w=rng.normal(0, 1 / 3, (ch, 1, 3, 3)).astype(np.float32), b=rng.normal(0, 0.1, ch).astype(np.float32), amax=1.0)
            c.update(macs_row=WOUT * ch * 9, outs_row=WOUT * ch)
        elif c['op'] in ('maxpool', 'avgpool', 'hswish', 'add'):
            c.update(macs_row=0, outs_row=WOUT * c['c'])
        elif c['op'] in ('up2n', 'up2b'):
            c.update(macs_row=0, outs_row=WOUT * c['c'] * (4 if c['op'] == 'up2n' else 2))   # per call: up2n writes 2 rows of 2*WOUT; up2b one row of 2*WOUT
        elif c['op'] == 'read':
            n = 160 if c['step'] == 2 else 80
            c.update(macs_row=0, outs_row=n * (1 if c['chans'] == 'g' else 3), n=n)
        elif c['op'] == 'mix':
            c.update(m=rng.integers(-2000, 2001, (c['nc'], 3)), bias=int(rng.integers(-1000, 1000)), shift=11, hi=1020, macs_row=c['n'] * 3 * c['nc'], outs_row=c['n'] * c['nc'])
        out.append(c)
    return out


def carr(name, typ, a, const=True, fmt='%d'):
    a = np.asarray(a).reshape(-1)
    body = ','.join((fmt % v) for v in a)
    return f"alignas(16) static {'const ' if const else ''}{typ} {name}[{len(a)}] = {{{body}}};\n"


def emit(c):
    i = c['id']; s = ''; W = WOUT
    if c['op'] == 'conv':
        p, k, st, cinp, coutp, ot = c['prec'], c['k'], c['stride'], c['cinp'], c['coutp'], c['ot']
        rs = (st * W + 2) * cinp; off = (rs + cinp) if k == 1 else 0
        if p == '16':
            if c['kind'] == 'A16': wp, nv = pack.pack_A(c['w'], cinp, 8, coutp)
            else: wp, nv = pack.pack_B(c['w'], cinp, 2, coutp)
            s += carr(f'W{i}', 'int16_t', wp, c['const']) + carr(f'B{i}', 'int32_t', pack.pack_bias(c['b'], c['shift'], coutp), c['const'])
            fn = f"enc_conv{c['kind']}_row<{k},{nv},{coutp},{ot}>"; ti = 'int16_t'
        elif p == '8':
            if c['kind'] == 'A8': wp, nv = pack.pack_A(c['w'], cinp, 16, coutp)
            elif c['kind'] == 'B8p': wp, nv = pack.pack_B(c['w'], cinp, 2, coutp)
            else: wp, nv = pack.pack_B(c['w'], cinp, 4, coutp)
            s += carr(f'W{i}', 'int16_t' if c['kind'] == 'B8p' else 'int8_t', wp, c['const']) + carr(f'B{i}', 'int32_t', pack.pack_bias(c['b'], c['shift'], coutp), c['const'])
            fn = f"enc_conv{c['kind']}_row<{k},{nv},{coutp},{ot}>"; ti = 'uint8_t'
        else:
            wp, nv = pack.pack_B(c['w'], cinp, 1, coutp)
            bb = np.zeros(coutp, np.float32); bb[:c['cout']] = c['b']
            s += carr(f'W{i}', 'float', wp, True, '%.9ef') + carr(f'B{i}', 'float', bb, True, '%.9ef')
            fn = f"enc_convBf_row<{k},{nv},{coutp}>"; ti = 'float'
        if not c['const']: s += f"void* keep_w{i}() {{ return (void*)W{i}; }}\nvoid* keep_b{i}() {{ return (void*)B{i}; }}\n"
        ob = coutp * (4 if p == 'f' else (1 if ot == 1 else 2))
        if p == 'f':
            call = f"{fn}(in + y * {st * rs}, {rs}, {st * cinp}, W{i}, B{i}, true, (float*)(OUTB + y * {W * ob}), {coutp}, {W})"
        else:
            call = f"{fn}(in + y * {st * rs}, {rs}, {st * cinp}, W{i}, B{i}, {c['shift']}, {c['lo']}, {c['hi']}, OUTB + y * {W * ob}, {ob}, {W})"
        s += f"__attribute__((noinline)) static void case{i}(int rows, const uint8_t* frame) {{ const {ti}* in = (const {ti}*)INB + {off};\n    for (int y = 0; y < rows; y++) {call};\n}}\n"
    elif c['op'] == 'stem':
        c0p, k, st, cout = c['c0p'], c['k'], c['stride'], c['cout']; pad = 1 if k == 3 else 0
        rs = (st * W + 2 * pad) * c0p; wp, npk = pack.pack_B_rows(c['w'], 2, c['c0'], c0p, cout)
        s += carr(f'W{i}', 'int16_t', wp) + carr(f'B{i}', 'int32_t', pack.pack_bias(c['b'], c['shift'], cout))
        rows = ', '.join(f"(const int16_t*)(INB + {f * (1 << 19)}) + (y * {st} + {ky}) * {rs}" for f in range(2) for ky in range(k))
        s += f"__attribute__((noinline)) static void case{i}(int rows, const uint8_t* frame) {{\n    for (int y = 0; y < rows; y++) {{ const int16_t* r[{2 * k}] = {{{rows}}};\n        enc_convB16_rows<{2 * k},{npk},{cout},1>(r, {st * c0p}, W{i}, B{i}, {c['shift']}, 0, 0, OUTB + y * {W * cout}, {cout}, {W}); }}\n}}\n"
    elif c['op'] == 'dw':
        p, ch, st = c['prec'], c['c'], c['stride']; rs = (st * W + 2) * ch
        wp = pack.pack_dw(c['w'], ch)
        if p == '16':
            s += carr(f'W{i}', 'int16_t', wp) + carr(f'B{i}', 'int16_t', c['b'])
            call = f"enc_dw16_row<{ch}>(in + y * {st * rs}, {rs}, {st * ch}, W{i}, B{i}, {c['shl']}, {c['lo']}, {c['hi']}, (int16_t*)OUTB + y * {W * ch}, {W})"; ti = 'int16_t'
        elif p == '8':
            s += carr(f'W{i}', 'int8_t', wp) + carr(f'B{i}', 'int16_t', np.asarray(c['b']) + (1 << (c['shift'] - 1)))
            call = f"enc_dw8_row<{ch}>(in + y * {st * rs}, {rs}, {st * ch}, W{i}, B{i}, {c['shift']}, OUTB + y * {W * ch}, {W})"; ti = 'uint8_t'
        else:
            s += carr(f'W{i}', 'float', wp.astype(np.float32) if False else np.asarray(c['w'], np.float32).reshape(ch, 9).T, True, '%.9ef') + carr(f'B{i}', 'float', c['b'], True, '%.9ef')
            call = f"enc_dwf_row<{ch}>(in + y * {st * rs}, {rs}, {st * ch}, W{i}, B{i}, true, (float*)OUTB + y * {W * ch}, {W})"; ti = 'float'
        s += f"__attribute__((noinline)) static void case{i}(int rows, const uint8_t* frame) {{ const {ti}* in = (const {ti}*)INB;\n    for (int y = 0; y < rows; y++) {call};\n}}\n"
    else:
        op = c['op']
        if op in ('maxpool', 'avgpool'):
            cb = c['c'] * c['tb']; rsb = 2 * W * cb
            call = f"enc_{op}2_row<{cb},{c['tb']}>(INB + y * {2 * rsb}, {rsb}, OUTB + y * {W * cb}, {W})"
        elif op == 'up2n':
            cb = c['c'] * c['tb']
            call = f"enc_up2_nearest_row<{cb}>(INB + y * {W * cb}, OUTB + (2 * y) * {2 * W * cb}, OUTB + (2 * y + 1) * {2 * W * cb}, {W})"
        elif op == 'up2b':   # input rows padded by one pixel each side (replicated by the test); output row 2y+1 of the map (ra = row y, rb = row y+1)
            ch = c['c']; rs = (W + 2) * ch
            call = f"enc_up2_bilinear_row<{ch}>((const int16_t*)INB + y * {rs} + {ch}, (const int16_t*)INB + (y + 1) * {rs} + {ch}, (int16_t*)OUTB + y * {2 * W * ch}, {W})"
        elif op == 'hswish':
            ch = c['c']; call = f"enc_hswish16_row<{ch}>((const int16_t*)INB + y * {W * ch}, (int16_t*)OUTB + y * {W * ch}, {c['s']}, {W})"
        elif op == 'add':
            nb = W * c['c'] * c['tb']; call = f"enc_add_row<{c['tb']}>(INB + y * {nb}, INB + {16 * nb} + y * {nb}, OUTB + y * {nb}, {nb})"
        elif op == 'read':
            st, n = c['step'], c['n']; o = 0 if st == 2 else 1; nch = 1 if c['chans'] == 'g' else 4
            f = 'enc_read_green_row' if c['chans'] == 'g' else 'enc_read_rgb0_row'
            call = f"{f}<{st}>(frame + ({st} * y + {o}) * 960, frame + ({st} * y + {o + 1}) * 960, (int16_t*)OUTB + y * {n * nch}, {n})"
        elif op == 'mix':
            n, nc = c['n'], c['nc']
            mm = np.zeros((nc, 8), np.int64); mm[:, 0:3] = c['m']; mm[:, 4:7] = c['m']
            s += carr(f'W{i}', 'int16_t', mm)
            call = f"enc_mix_row<{nc}>((const int16_t*)INB + y * {4 * n}, W{i}, {c['bias'] + (1 << (c['shift'] - 1))}, {c['shift']}, {c['hi']}, (int16_t*)OUTB + y * {n * nc}, {n})"
        s += f"__attribute__((noinline)) static void case{i}(int rows, const uint8_t* frame) {{\n    for (int y = 0; y < rows; y++) {call};\n}}\n"
    return s


def main(outdir):
    cs = cases()
    txt = '// generated by fuel/gen_bench.py\n'
    for c in cs: txt += f"// case {c['id']}: {c['name']}\n" + emit(c)
    txt += "static void run_case(int id, int rows, const uint8_t* frame) {\n    switch (id) {\n" + ''.join(f"    case {c['id']}: case{c['id']}(rows, frame); break;\n" for c in cs) + "    default: break;\n    }\n}\n"
    Path(outdir, 'bench_cases.h').write_text(txt)
    print(len(cs), 'cases ->', Path(outdir, 'bench_cases.h'))


if __name__ == '__main__':
    main(sys.argv[1])
