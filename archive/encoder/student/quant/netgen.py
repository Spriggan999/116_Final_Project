"""netgen.py: (spec, integer weights) -> C++ header for the wasm kernel, and the matching integer reference in PyTorch.

    weights[layer name] = dict(w=[Cout,Cin,KH,KW] ints, b=[Cout] ints, shift=int)      (stem, pw, conv3, dw)
    weights['mix'] = dict(m=[NC,3], bias=int, shift=int, hi=int)                       (chans mix1 / mix2)
Integer contract (same as enc_kernel.h and pack.ref_*):
    image   : int16 2x2 block sums of the frame, 0..1020 (green / RGB / mixed)
    stem    : int16 weights, acc int32, out = clamp((acc + b + 2^(s-1)) >> s, 0, 127)
    pw/conv3: int8 weights in [-127, 127] on 7-bit inputs, int32 acc, same requantisation; o16 heads: int16 saturation, no ReLU
    dw      : int8 weights, int16 acc (sum|w| * 127 + |b + 2^(s-1)| <= 32767), out = clamp((acc + b + 2^(s-1)) >> s, 0, 127)
    up2     : nearest; add: min(a + b, 127)
"""
import sys
from pathlib import Path
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh: numpy < 2.3 corrupts large arrays here"
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pack


def random_weights(spec, seed=0):
    """weights that respect the integer contract and keep activations in a useful range (fuel is data independent)"""
    rng = np.random.default_rng(seed); W = {}
    if spec['chans'].startswith('mix'): W['mix'] = dict(m=rng.integers(-1500, 1501, (spec['c0'], 3)), bias=int(rng.integers(0, 2000)), shift=11, hi=1020)
    for l in spec['layers']:
        op = l['op']
        if op == 'stem':
            n = l['cin'] * l['k'] ** 2; w = rng.integers(-800, 801, (l['cout'], l['cin'], l['k'], l['k'])); b = rng.integers(0, 2 ** 18, l['cout'])
            W[l['name']] = dict(w=w, b=b, shift=int(np.ceil(np.log2(800 * 600 * np.sqrt(n) / 3 / 30))))
        elif op in ('pw', 'conv3'):
            k = 1 if op == 'pw' else 3; n = l['cin'] * k * k
            w = rng.integers(-127, 128, (l['cout'], l['cin'], k, k)); b = rng.integers(0, 2 ** 11, l['cout'])
            W[l['name']] = dict(w=w, b=b, shift=int(max(1, np.ceil(np.log2(127 * 50 * np.sqrt(n) / 3 / (2000 if l.get('o16') else 30))))))
        elif op == 'dw':
            W[l['name']] = dict(w=rng.integers(-27, 28, (l['cout'], 1, 3, 3)), b=rng.integers(-100, 400, l['cout']), shift=5)
    return W


def check_weights(spec, W):
    """assert the integer contract (no accumulator overflow by construction)"""
    for l in spec['layers']:
        if l['name'] not in W: continue
        w, b, s = np.asarray(W[l['name']]['w'], np.int64), np.asarray(W[l['name']]['b'], np.int64), W[l['name']]['shift']
        r = (1 << (s - 1)) if s > 0 else 0
        if l['op'] == 'stem':
            assert np.abs(w).max() <= 32767; assert (np.abs(w).reshape(len(w), -1).sum(1) * 1020 + np.abs(b + r)).max() < 2 ** 31, l['name']
        elif l['op'] in ('pw', 'conv3'):
            assert np.abs(w).max() <= 127, l['name']; assert (np.abs(w).reshape(len(w), -1).sum(1) * 127 + np.abs(b + r)).max() < 2 ** 31
        elif l['op'] == 'dw':
            assert np.abs(w).max() <= 127; assert (np.abs(w).reshape(len(w), -1).sum(1) * 127 + np.abs(b + r)).max() <= 32767, l['name']


# ----------------------------------------------------------------------------- integer reference (PyTorch)
def read_image(spec, W, frame):
    """frame [240,320,3] uint8 -> image tensor [1, c0, hi, wi] (int64)"""
    if spec['chans'] == 'g': x = pack.ref_read(frame, spec['step'], 'g')[None]
    else:
        x = pack.ref_read(frame, spec['step'], 'rgb0')
        if spec['chans'] == 'rgb': x = np.transpose(x[:, :, :3], (2, 0, 1))
        else: m = W['mix']; x = np.transpose(pack.ref_mix(x, m['m'], m['bias'], m['shift'], m['hi']), (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(x))[None].long()


def run_ref(spec, W, frame_cur, frame_prev):
    """-> dict tensor name -> [1,C,H,W] int64 (every layer)"""
    T = {'img': torch.cat([read_image(spec, W, frame_cur), read_image(spec, W, frame_prev)], 1)}
    for l in spec['layers']:
        op = l['op']; x = T[l['src']]; p = W.get(l['name'])
        if op == 'stem':
            acc = F.conv2d(x.double(), torch.as_tensor(np.asarray(p['w']), dtype=torch.float64), torch.as_tensor(np.asarray(p['b']), dtype=torch.float64), stride=l['s'], padding=l['pad'])
            y = torch.floor((acc + (1 << (p['shift'] - 1))) / (1 << p['shift'])).clamp(0, 127).long()
        elif op in ('pw', 'conv3'): y = pack.ref_conv(x, np.asarray(p['w']), np.asarray(p['b']), p['shift'], l.get('s', 1), 0 if l.get('o16') else 1, -32768, 32767)
        elif op == 'dw': y = pack.ref_dw8(x, np.asarray(p['w']), np.asarray(p['b']), p['shift'], l.get('s', 1))
        elif op == 'up2': y = pack.ref_up2_nearest(x)
        elif op == 'add': y = pack.ref_add(x, T[l['src2']], 1)
        T[l['name']] = y
    return T


def run_tail_ref(spec, W, deep_int, logf=0.0):
    """float32 reference of the tail: deep_int [1,C,H,W] integer tensor of W['tail']['src'] -> [NO]"""
    t = W['tail']; x = deep_int[0].double().numpy(); C, H, Wd = x.shape; RH, RW = H // 3, Wd // 4
    pooled = x.reshape(C, 3, RH, 4, RW).sum((2, 4)) / (RH * RW * 127.0)
    v = np.concatenate([pooled.reshape(-1), [logf]]).astype(np.float32)
    h = np.maximum(np.asarray(t['w1'], np.float32) @ v + np.asarray(t['b1'], np.float32), 0)
    return np.asarray(t['w2'], np.float32) @ h + np.asarray(t['b2'], np.float32)


# ----------------------------------------------------------------------------- C++ generation
def carr(name, typ, a):
    a = np.asarray(a).reshape(-1)
    return f"alignas(16) static const {typ} {name}[{len(a)}] = {{{','.join(str(int(v)) for v in a)}}};\n"


def generate(spec, W, out_path):
    check_weights(spec, W)
    hi, wi, c0p, pad, step = spec['hi'], spec['wi'], spec['c0p'], spec['img_pad'], spec['step']
    irs = (wi + 2 * pad) * c0p; o = 0 if step == 2 else 1
    s = f"// generated by quant/netgen.py: student {spec['name']}\n#include \"enc_kernel.h\"\n"
    s += f"alignas(16) static int16_t ENC_IMG[2][{(hi + 2 * pad) * irs + 64}];\nstatic int enc_cur = 0;\n"
    T = {}
    for l in spec['layers']:
        ty = 'int16_t' if l['typ'] == 'i16' else 'uint8_t'
        s += f"alignas(16) static {ty} T_{l['name']}[{(l['h'] + 2) * (l['w'] + 2) * l['coutp'] + 64}];   // {l['h']}x{l['w']}x{l['coutp']} {l['typ']}, 1-pixel zero border\n"
        T[l['name']] = l
    def interior(l, y='y'): return f"T_{l['name']} + (({y}) + 1) * {(l['w'] + 2) * l['coutp']} + {l['coutp']}"
    def rstride(l): return (l['w'] + 2) * l['coutp']
    items = []   # (function name, rows)
    # ---- reader
    dst = f"ENC_IMG[enc_cur] + (y + {pad}) * {irs} + {pad * c0p}"
    r0, r1 = f"frame + ({step} * y + {o}) * 960", f"frame + ({step} * y + {o + 1}) * 960"
    if spec['chans'] == 'g': body = f"enc_read_green_row<{step}>({r0}, {r1}, {dst}, {wi});"
    elif spec['chans'] == 'rgb': body = f"enc_read_rgb0_row<{step}>({r0}, {r1}, {dst}, {wi});"
    else:
        m = W['mix']; nc = spec['c0']; mm = np.zeros((nc, 8), np.int64); mm[:, 0:3] = m['m']; mm[:, 4:7] = m['m']
        s += carr('W_mix', 'int16_t', mm) + f"alignas(16) static int16_t ENC_ROW[{4 * wi + 16}];\n"
        body = f"enc_read_rgb0_row<{step}>({r0}, {r1}, ENC_ROW, {wi}); enc_mix_row<{nc}>(ENC_ROW, W_mix, {m['bias'] + (1 << (m['shift'] - 1))}, {m['shift']}, {m['hi']}, {dst}, {wi});"
    s += f"__attribute__((noinline)) static void L_read(const uint8_t* frame, int y0, int y1) {{ for (int y = y0; y < y1; y++) {{ {body} }} }}\n"
    items.append(('read', hi))
    # ---- layers
    for l in spec['layers']:
        n = l['name']; op = l['op']; p = W.get(n); rows = l['h']
        if op == 'stem':
            k, st = l['k'], l['s']; wp, npk = pack.pack_B_rows(np.asarray(p['w']), spec['frames'], spec['c0'], c0p, l['coutp'])
            s += carr(f'W_{n}', 'int16_t', wp) + carr(f'B_{n}', 'int32_t', pack.pack_bias(p['b'], p['shift'], l['coutp']))
            rl = ', '.join(f"ENC_IMG[enc_cur{'' if f == 0 else ' ^ 1'}] + (y * {st} + {ky}) * {irs}" for f in range(spec['frames']) for ky in range(k))
            body = f"const int16_t* r[{spec['frames'] * k}] = {{{rl}}}; enc_convB16_rows<{spec['frames'] * k},{npk},{l['coutp']},1>(r, {st * c0p}, W_{n}, B_{n}, {p['shift']}, 0, 0, {interior(l)}, {l['coutp']}, {l['w']});"
        elif op in ('pw', 'conv3'):
            src = T[l['src']]; k = 1 if op == 'pw' else 3; st = l.get('s', 1); cin = src['coutp']; ot = 0 if l['typ'] == 'i16' else 1
            inp = f"T_{src['name']} + (y + 1) * {rstride(src)} + {cin}" if k == 1 else f"T_{src['name']} + (y * {st}) * {rstride(src)}"
            wq, nq = pack.pack_B(np.asarray(p['w']), cin, 4, l['coutp']); wpp, npk = pack.pack_B(np.asarray(p['w']), cin, 2, l['coutp'])
            s += "#ifndef ENC_PLAIN\n" + carr(f'W_{n}', 'int8_t', wq) + "#else\n" + carr(f'W_{n}', 'int16_t', wpp) + "#endif\n" + carr(f'B_{n}', 'int32_t', pack.pack_bias(p['b'], p['shift'], l['coutp']))
            ob = l['coutp'] * (2 if ot == 0 else 1); args = f"({inp}, {rstride(src)}, {st * cin}, W_{n}, B_{n}, {p['shift']}, -32768, 32767, {interior(l)}, {ob}, {l['w']});"
            body = f"\n#ifndef ENC_PLAIN\n    enc_convB8_row<{k},{nq},{l['coutp']},{ot}>{args}\n#else\n    enc_convB8p_row<{k},{npk},{l['coutp']},{ot}>{args}\n#endif\n"
        elif op == 'dw':
            src = T[l['src']]; st = l.get('s', 1); c = l['coutp']
            s += carr(f'W_{n}', 'int8_t', pack.pack_dw(np.asarray(p['w']), c)) + carr(f'B_{n}', 'int16_t', np.asarray(p['b']) + (1 << (p['shift'] - 1)))
            body = f"enc_dw8_row<{c}>(T_{src['name']} + (y * {st}) * {rstride(src)}, {rstride(src)}, {st * c}, W_{n}, B_{n}, {p['shift']}, {interior(l)}, {l['w']});"
        elif op == 'up2':
            src = T[l['src']]; rows = src['h']
            body = f"enc_up2_nearest_row<{l['coutp']}>({interior(src)}, {interior(l, '2 * y')}, {interior(l, '2 * y + 1')}, {src['w']});"
        elif op == 'add':
            body = f"enc_add_row<1>({interior(T[l['src']])}, {interior(T[l['src2']])}, {interior(l)}, {l['w'] * l['coutp']});"
        s += f"// {n}: {op} -> {l['h']}x{l['w']}x{l['cout']}\n__attribute__((noinline)) static void L_{n}(int y0, int y1) {{ for (int y = y0; y < y1; y++) {{ {body} }} }}\n"
        items.append((n, rows))
    # ---- optional float tail (pose / gravity): 3x4 average pool of a byte tensor (+ logf) -> FC + ReLU -> FC, f32
    if 'tail' in W:
        t = W['tail']; d = T[t['src']]; C = d['coutp']; RH, RW = d['h'] // 3, d['w'] // 4; n1 = 12 * C + 1
        w1 = np.asarray(t['w1'], np.float32); w2 = np.asarray(t['w2'], np.float32); P = w1.shape[0]; NO = w2.shape[0]
        assert P % 4 == 0 and NO <= 16 and d['h'] % 3 == 0 and d['w'] % 4 == 0 and C % 16 == 0 and w1.shape[1] == n1
        perm = [c * 12 + q for q in range(12) for c in range(C)] + [12 * C]      # torch order (c, cell) -> kernel order (cell, c)
        w1p, _ = pack.pack_B(w1[:, perm][:, :, None, None], n1, 1, P); w2p, _ = pack.pack_B(w2[:, :, None, None], P, 1, 16)
        b2 = np.zeros(16, np.float32); b2[:NO] = np.asarray(t['b2'], np.float32)
        fa = lambda name, a: f"alignas(16) static const float {name}[{np.asarray(a).size}] = {{{','.join('%.9ef' % v for v in np.asarray(a).reshape(-1))}}};\n"
        s += fa('TW1', w1p) + fa('TB1', np.asarray(t['b1'], np.float32)) + fa('TW2', w2p) + fa('TB2', b2)
        s += f"alignas(16) static float ENC_POOL[{n1 + 15}]; alignas(16) static float ENC_HID[{P}]; alignas(16) static float ENC_TAIL[16]; static float enc_logf = 0;\n"
        s += f"""// tail: pool {d['name']} ({d['h']}x{d['w']}x{C}) over 3x4 cells -> FC {n1}->{P} ReLU -> FC {P}->{NO}
__attribute__((noinline)) static void L_tail(int y0, int y1) {{
    (void)y0; (void)y1;
    for (int q = 0; q < 12; q++) {{
        const int py = q / 4, px = q % 4; v128_t lo[{C // 16}], hi[{C // 16}];
        ENC_UNROLL for (int i = 0; i < {C // 16}; i++) lo[i] = hi[i] = wasm_i16x8_const_splat(0);
        for (int y = py * {RH}; y < (py + 1) * {RH}; y++) {{
            const uint8_t* r = T_{d['name']} + (y + 1) * {rstride(d)} + (1 + px * {RW}) * {C};
            for (int x = 0; x < {RW}; x++, r += {C}) ENC_UNROLL for (int i = 0; i < {C // 16}; i++) {{ const v128_t v = wasm_v128_load(r + 16 * i);
                lo[i] = wasm_i16x8_add(lo[i], wasm_u16x8_extend_low_u8x16(v)); hi[i] = wasm_i16x8_add(hi[i], wasm_u16x8_extend_high_u8x16(v)); }}
        }}
        float* o = ENC_POOL + q * {C}; const v128_t k = wasm_f32x4_splat({1.0 / (RH * RW * 127):.9e}f);
        ENC_UNROLL for (int i = 0; i < {C // 16}; i++) {{
            wasm_v128_store(o + 16 * i, wasm_f32x4_mul(wasm_f32x4_convert_u32x4(wasm_u32x4_extend_low_u16x8(lo[i])), k));
            wasm_v128_store(o + 16 * i + 4, wasm_f32x4_mul(wasm_f32x4_convert_u32x4(wasm_u32x4_extend_high_u16x8(lo[i])), k));
            wasm_v128_store(o + 16 * i + 8, wasm_f32x4_mul(wasm_f32x4_convert_u32x4(wasm_u32x4_extend_low_u16x8(hi[i])), k));
            wasm_v128_store(o + 16 * i + 12, wasm_f32x4_mul(wasm_f32x4_convert_u32x4(wasm_u32x4_extend_high_u16x8(hi[i])), k));
        }}
    }}
    ENC_POOL[{12 * C}] = enc_logf;
    enc_convBf_row<1, {n1}, {P}>(ENC_POOL, 0, 0, TW1, TB1, true, ENC_HID, {P}, 1);
    enc_convBf_row<1, {P}, 16>(ENC_HID, 0, 0, TW2, TB2, false, ENC_TAIL, 16, 1);
}}
static inline const float* enc_tail() {{ return ENC_TAIL; }}
#define ENC_HAS_TAIL 1
"""
        items.append(('tail', 1))
    else:
        s += "static float enc_logf = 0; static inline const float* enc_tail() { return 0; }\n"
    # ---- executor
    tot = sum(r for _, r in items)
    s += f"#define ENC_ITEMS {tot}\n#define ENC_LAYERS {len(items)}\nstatic const int ENC_LAYER_ROWS[ENC_LAYERS] = {{{','.join(str(r) for _, r in items)}}};\n"
    s += "// run work items [i0, i1) of one evaluation (items = rows, layer after layer; item 0 starts a new evaluation: the image slots swap)\n"
    s += "static void enc_run(const uint8_t* frame, int i0, int i1) {\n    if (i0 == 0) enc_cur ^= 1;\n    int a, b;\n"
    acc = 0
    for n, r in items:
        call = "L_read(frame, a, b)" if n == 'read' else f"L_{n}(a, b)"
        s += f"    a = (i0 > {acc} ? i0 : {acc}) - {acc}; b = (i1 < {acc + r} ? i1 : {acc + r}) - {acc}; if (a < b) {call};\n"; acc += r
    s += "}\n"
    last = spec['layers'][-1]
    s += f"#define ENC_OUT_H {last['h']}\n#define ENC_OUT_W {last['w']}\n#define ENC_OUT_C {last['coutp']}\n"
    s += f"static inline const int16_t* enc_out(int y, int x) {{ return T_{last['name']} + (y + 1) * {(last['w'] + 2) * last['coutp']} + (x + 1) * {last['coutp']}; }}\n"
    s += "static void* enc_tensor(int k) {\n    switch (k) {\n" + ''.join(f"    case {i}: return T_{l['name']};\n" for i, l in enumerate(spec['layers'])) + "    default: return 0;\n    }\n}\n"
    Path(out_path).write_text(s)
    return items
