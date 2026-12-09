"""Student size ladder: network specs shared by the wasm generator (quant/netgen.py), the integer reference (quant/qnet.py)
and the PyTorch training models (models.py).

A spec is input + a list of layers. All students are early-fusion pair networks: the stem sees the current and the previous
frame (two buffers, no copy), every later layer works on 7-bit activations (bytes, int8 weights).
  input : chans 'g' (green), 'rgb', 'mix1' / 'mix2' (learned 3->1 / 3->2 colour mix); step 4 -> 80x60, step 2 -> 160x120
  layers: stem (k, s, c)        conv over [cur, prev] image, ReLU, -> bytes
          dw (s)                depthwise 3x3, ReLU
          pw (c[, o16])         1x1 conv, ReLU -> bytes; o16: linear int16 output (heads)
          conv3 (c[, s])        full 3x3 conv, ReLU
          up2                   nearest x2
          add (src2)            saturating add with a named earlier tensor
          'name' names the output tensor, 'src' picks a named input (default: previous layer).
Inference-time head: 8 int16 channels on the output grid:
  0 log metric depth, 1 depth log-sigma, 2 flow u, 3 flow v (to the previous frame, output-grid-independent units set by the
  exporter), 4 flow log-sigma, 5 validity logit, 6 relative (scale-free) log depth, 7 keypoint/repeatability score.
"""
HEAD_C = 8
C0 = {'g': 1, 'rgb': 3, 'mix1': 1, 'mix2': 2}


def block(c, s=1): return [dict(op="dw", s=s), dict(op="pw", c=c)]


def blocks(c, n): return [l for _ in range(n) for l in block(c)]


def make_spec(name, chans='g', nblk=None):
    """nblk: number of plain blocks in the S1 trunk (default 4); used for equal-fuel colour comparisons."""
    L = []
    if name == 'S0':      # ~0.3 M fuel: 80x60 -> 20x15 grid
        step = 4
        L += [dict(op='stem', k=4, s=4, c=16)] + block(32) + [dict(op='pw', c=HEAD_C, o16=True, name='head')]
    elif name == 'S1':    # ~1 M: 80x60 -> 20x15
        step = 4
        L += [dict(op='stem', k=2, s=2, c=16)] + block(32, 2) + blocks(32, 4 if nblk is None else nblk) + [dict(op='pw', c=HEAD_C, o16=True, name='head')]
    elif name == 'S2':    # ~4 M: 160x120 -> 40x30
        step = 2
        L += [dict(op='stem', k=2, s=2, c=16)] + block(32, 2) + block(32) + block(32)
        L[-1]['name'] = 'f4'                                                                     # 40x30x32 skip
        L += block(64, 2) + blocks(64, 2) + [dict(op='pw', c=32), dict(op='up2'), dict(op='add', src2='f4')] + block(32)
        L += [dict(op='pw', c=HEAD_C, o16=True, name='head')]
    elif name == 'S3':    # ~15 M: 160x120 -> 40x30
        step = 2
        L += [dict(op='stem', k=2, s=2, c=16)] + block(32) + block(64, 2) + blocks(64, 3)
        L[-1]['name'] = 'f4'                                                                     # 40x30x64 skip
        L += block(128, 2) + blocks(128, 3) + [dict(op='pw', c=64), dict(op='up2'), dict(op='add', src2='f4')] + block(64)
        L += [dict(op='pw', c=HEAD_C, o16=True, name='head')]
    else:
        raise KeyError(name)
    return resolve(dict(name=f'{name}_{chans}' + ('' if nblk is None else f'_b{nblk}'), size=name, chans=chans, step=step, frames=2, layers=[dict(l) for l in L]))


def resolve(spec):
    """fill in tensor names and shapes: each layer gets src, name, h, w, cin, cout, typ ('u7' bytes or 'i16')."""
    hi, wi = (60, 80) if spec['step'] == 4 else (120, 160)
    spec.update(hi=hi, wi=wi, c0=C0[spec['chans']], c0p=4 if spec['chans'] == 'rgb' else C0[spec['chans']])
    T = {}; prev = None
    for i, l in enumerate(spec['layers']):
        l.setdefault('name', f't{i}'); op = l['op']
        if op == 'stem':
            l.update(src='img', cin=spec['frames'] * spec['c0'], pad=1 if l['k'] == 3 else 0)
            h, w, c = hi // l['s'], wi // l['s'], l['c']; spec['img_pad'] = l['pad']
        else:
            l.setdefault('src', prev); sh, sw, sc, st = T[l['src']]
            assert st == 'u7', f"layer {i} reads a non-byte tensor"
            if op == 'dw': h, w, c = sh // l.get('s', 1), sw // l.get('s', 1), sc
            elif op == 'pw': h, w, c = sh, sw, l['c']
            elif op == 'conv3': h, w, c = sh // l.get('s', 1), sw // l.get('s', 1), l['c']
            elif op == 'up2': h, w, c = 2 * sh, 2 * sw, sc
            elif op == 'add': assert T[l['src2']][:3] == (sh, sw, sc); h, w, c = sh, sw, sc
            else: raise KeyError(op)
            l['cin'] = sc
        typ = 'i16' if l.get('o16') else 'u7'
        cp = (c + 7) // 8 * 8 if typ == 'i16' else (c + 15) // 16 * 16
        assert typ == 'i16' or cp == c, 'byte tensors need channels % 16 == 0'
        l.update(h=h, w=w, cout=c, coutp=cp, typ=typ); T[l['name']] = (h, w, c, typ); prev = l['name']
    return spec


def macs(spec):
    m = 0
    for l in spec['layers']:
        n = l['h'] * l['w']
        if l['op'] == 'stem': m += n * l['cout'] * l['cin'] * l['k'] ** 2
        elif l['op'] == 'dw': m += n * l['cout'] * 9
        elif l['op'] == 'pw': m += n * l['cout'] * l['cin']
        elif l['op'] == 'conv3': m += n * l['cout'] * l['cin'] * 9
    return m


def n_weights(spec):
    m = 0
    for l in spec['layers']:
        if l['op'] == 'stem': m += l['cout'] * (l['cin'] * l['k'] ** 2 + 1)
        elif l['op'] == 'dw': m += l['cout'] * 10
        elif l['op'] == 'pw': m += l['cout'] * (l['cin'] + 1)
        elif l['op'] == 'conv3': m += l['cout'] * (l['cin'] * 9 + 1)
    return m


if __name__ == '__main__':
    for n in ('S0', 'S1', 'S2', 'S3'):
        for ch in ('g', 'rgb', 'mix1'):
            s = make_spec(n, ch); print(f"{s['name']:9s} input {s['wi']}x{s['hi']} x{s['frames']} frames  layers {len(s['layers']):2d}  MACs {macs(s):>9,}  weights {n_weights(s):>7,}  out {s['layers'][-1]['w']}x{s['layers'][-1]['h']}")
