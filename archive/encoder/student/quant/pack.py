"""Weight packers (canonical -> kernel layouts) and the PyTorch integer reference of every kernel op (enc_kernel.h).

Canonical weights: w[Cout, Cin, KH, KW] integers, bias[Cout] integers WITHOUT the rounding term; activations NCHW int64 tensors.
All reference maths is exact integer arithmetic (torch float64 convolutions of integers < 2^53, then floor shifts).
"""
import numpy as np
assert tuple(int(v) for v in np.__version__.split(".")[:2]) >= (2, 3), "use tools/env.sh: numpy < 2.3 corrupts large arrays here"
import torch
import torch.nn.functional as F


def ceil_to(n, m): return (n + m - 1) // m * m


# ----------------------------------------------------------------------------- packers
def run_weights(w, cin_pad):
    """[Cout, Cin, KH, KW] -> [Cout, KH, KW*cin_pad] (HWC run per kernel row, channels padded with zeros)."""
    co, ci, kh, kw = w.shape
    r = np.zeros((co, kh, kw, cin_pad), np.float32 if w.dtype.kind == "f" else np.int64); r[:, :, :, :ci] = np.transpose(w, (0, 2, 3, 1))
    return r.reshape(co, kh, kw * cin_pad)


def pack_A(w, cin_pad, lanes, cout_pad):
    """form A: [cout_pad][KH][NV*lanes], NV = ceil(KW*cin_pad / lanes). lanes 8 (int16) or 16 (int8)."""
    r = run_weights(w, cin_pad); co, kh, n = r.shape; nv = ceil_to(n, lanes) // lanes
    out = np.zeros((cout_pad, kh, nv * lanes), r.dtype); out[:co, :, :n] = r
    return out, nv


def pack_B(w, cin_pad, grp, cout_pad):
    """form B: [cout_pad/4][KH*NP][4*grp], NP = ceil(KW*cin_pad / grp); grp 2 (int16 pairs), 4 (int8 quads), 1 (f32 scalars)."""
    r = run_weights(w, cin_pad); co, kh, n = r.shape; npk = ceil_to(n, grp) // grp
    full = np.zeros((cout_pad, kh, npk * grp), r.dtype); full[:co, :, :n] = r
    full = full.reshape(cout_pad // 4, 4, kh * npk, grp)            # [g][j][k][e]
    return np.transpose(full, (0, 2, 1, 3)).reshape(cout_pad // 4, kh * npk, 4 * grp), npk


def pack_B_rows(w, frames, c0, c0p, cout_pad):
    """form B over a row list (enc_convB16_rows): w [Cout, frames*c0, KH, KW]; rows ordered (frame, ky), run index kx*c0p + c.
    -> [cout_pad/4][NR*NP][8], NR = frames*KH, NP = ceil(KW*c0p / 2)"""
    co, _, kh, kw = w.shape; n = kw * c0p; npk = ceil_to(n, 2) // 2
    full = np.zeros((cout_pad, frames, kh, kw, c0p + (2 * npk - n if kw * c0p % 2 else 0)), np.int64)[..., :c0p]
    full = np.zeros((cout_pad, frames, kh, npk * 2), np.int64)
    for f in range(frames):
        for c in range(c0):
            for kx in range(kw): full[:co, f, :, kx * c0p + c] = w[:, f * c0 + c, :, kx]
    full = full.reshape(cout_pad // 4, 4, frames * kh * npk, 2)
    return np.transpose(full, (0, 2, 1, 3)).reshape(cout_pad // 4, frames * kh * npk, 8), npk


def pack_bias(b, shift, cout_pad):
    out = np.zeros(cout_pad, np.int64); out[:len(b)] = b
    return out + ((1 << (shift - 1)) if shift > 0 else 0)


def pack_dw(w, c_pad):
    """depthwise [C, 1, 3, 3] -> [9][c_pad]"""
    c = w.shape[0]; out = np.zeros((9, c_pad), np.int64); out[:, :c] = w.reshape(c, 9).T
    return out


# ----------------------------------------------------------------------------- reference ops (torch, exact)
def _i(x): return torch.as_tensor(np.asarray(x), dtype=torch.float64)


def ref_conv(x, w, b, shift, stride, out_type, lo=0, hi=32767):
    """x [N,Cin,H,W] ints; returns ints. out_type 0: int16 clamp [lo,hi] after int16 saturation; 1: 7-bit ReLU."""
    k = w.shape[-1]
    acc = F.conv2d(x.double(), _i(w), _i(b), stride=stride, padding=k // 2)
    q = torch.floor((acc + ((1 << (shift - 1)) if shift > 0 else 0)) / (1 << shift))
    if out_type == 0: q = q.clamp(-32768, 32767).clamp(lo, hi)
    else: q = q.clamp(0, 127)
    return q.long()


def ref_dw16(x, w, b, shl, stride, lo, hi):
    """Q15 depthwise: sequential saturating sum of rounded products (tap order ky, kx), then << shl (wrapping), clamp."""
    n, c, h, wd = x.shape
    xp = F.pad(x.double(), (1, 1, 1, 1))
    s = _i(b).view(1, c, 1, 1).expand(n, c, (h - 1) // stride + 1, (wd - 1) // stride + 1).clone()
    for t in range(9):
        ky, kx = divmod(t, 3)
        a = xp[:, :, ky:ky + h:stride, kx:kx + wd:stride]
        p = torch.floor((a * _i(w[:, 0, ky, kx]).view(1, c, 1, 1) + 16384) / 32768).clamp(-32768, 32767)
        s = (s + p).clamp(-32768, 32767)
    if shl: s = torch.remainder(s * (1 << shl) + 32768, 65536) - 32768
    return s.clamp(lo, hi).long()


def ref_dw8(x, w, b, shift, stride):
    acc = F.conv2d(x.double(), _i(w), _i(b), stride=stride, padding=1, groups=x.shape[1])
    acc = torch.remainder(acc + ((1 << (shift - 1)) if shift > 0 else 0) + 32768, 65536) - 32768    # int16 accumulators wrap
    return torch.floor(acc / (1 << shift)).clamp(0, 127).long()


def ref_maxpool2(x): return F.max_pool2d(x.double(), 2).long()


def ref_avgpool2(x, tb):
    a, b, d, e = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2], x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
    if tb == 2: return (a + b + d + e + 2) >> 2
    return (((a + b + 1) >> 1) + ((d + e + 1) >> 1) + 1) >> 1


def ref_up2_nearest(x): return x.repeat_interleave(2, 2).repeat_interleave(2, 3)


def ref_up2_bilinear(x):
    """(9a + 3b + 3c + d + 8) >> 4 with edge clamping = torch bilinear x2, align_corners=False, in fixed point."""
    xp = F.pad(x.double(), (1, 1, 1, 1), mode='replicate').long()
    n, c, h, w = x.shape; out = torch.zeros(n, c, 2 * h, 2 * w, dtype=torch.long)
    for dy in (0, 1):
        ra = xp[:, :, 1:h + 1]; rb = xp[:, :, 0:h] if dy == 0 else xp[:, :, 2:h + 2]
        m = 3 * ra + rb                                   # [n,c,h,w+2]
        out[:, :, dy::2, 0::2] = (3 * m[..., 1:w + 1] + m[..., 0:w] + 8) >> 4
        out[:, :, dy::2, 1::2] = (3 * m[..., 1:w + 1] + m[..., 2:w + 2] + 8) >> 4
    return out


def ref_hswish16(x, s):
    m = 32767 // (6 * s)
    t = (x + 3 * s).clamp(-32768, 32767).clamp(0, 6 * s)
    return torch.floor((x.double() * (t * m).double() + 16384) / 32768).clamp(-32768, 32767).long()


def ref_add(a, b, tb): return (a + b).clamp(-32768, 32767) if tb == 2 else (a + b).clamp(0, 127)


# input readers (numpy; frame [240,320,3] uint8)
def ref_read(frame, step, chans):
    """2x2 block sums (0..1020). step 2: 160x120 (all pixels); step 4: 80x60 from the central 2x2 of each 4x4 block.
    chans 'g' -> [H,W]; 'rgb0' -> [H,W,4]."""
    f = frame.astype(np.int64)
    o = 0 if step == 2 else 1
    s = f[o::step] + f[o + 1::step]; s = s[:, o::step] + s[:, o + 1::step]
    if chans == 'g': return s[:, :, 1]
    return np.concatenate([s, np.zeros_like(s[:, :, :1])], 2)


def ref_mix(rgb0, m, bias, shift, hi):
    """rgb0 [H,W,4], m [NC,3] -> [H,W,NC]: clamp((m . rgb + bias + round) >> shift, 0, hi)"""
    acc = rgb0[:, :, :3] @ np.asarray(m, np.int64).T + bias + (1 << (shift - 1))
    return np.clip(acc >> shift, 0, hi)
