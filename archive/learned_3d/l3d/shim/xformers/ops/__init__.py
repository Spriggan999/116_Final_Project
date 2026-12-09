import torch
import torch.nn.functional as F
from . import fmha


def _pad(x, lens):
    """x [M, H, C] -> [S, L, H, C] padded segments + valid mask [S, L]."""
    lens_t = torch.tensor(lens, device=x.device)
    off = torch.cumsum(lens_t, 0) - lens_t
    L = int(max(lens)); ar = torch.arange(L, device=x.device)
    valid = ar[None] < lens_t[:, None]
    idx = torch.where(valid, off[:, None] + ar[None], torch.zeros_like(ar[None]))
    return x[idx], valid


def memory_efficient_attention(q, k, v, attn_bias=None, **kw):
    # xformers layout [B, N, H, C]
    if attn_bias is None:
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    m = attn_bias
    qs, qv = _pad(q[0], m.q_seqlen); ks, kv_ = _pad(k[0], m.kv_seqlen); vs, _ = _pad(v[0], m.kv_seqlen)
    out = torch.empty_like(q[0])
    S = qs.shape[0]; step = max(1, int(2 ** 31 // max(1, qs.shape[1] * ks.shape[1] * qs.shape[2] * 4)))
    lens_t = torch.tensor(m.q_seqlen, device=q.device); off = torch.cumsum(lens_t, 0) - lens_t
    for s0 in range(0, S, step):
        s1 = min(S, s0 + step)
        mask = kv_[s0:s1, None, None, :]
        o = F.scaled_dot_product_attention(qs[s0:s1].transpose(1, 2), ks[s0:s1].transpose(1, 2), vs[s0:s1].transpose(1, 2), attn_mask=mask).transpose(1, 2)
        sel = qv[s0:s1]
        idx = (off[s0:s1, None] + torch.arange(qs.shape[1], device=q.device)[None])[sel]
        out[idx] = o[sel]
    return out[None]
