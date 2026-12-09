"""GPU-side augmentation. Owner: encteacher.
photometric(): pair-consistent appearance changes + small per-frame differences; random grey / green replication.
selfsup_pairs(): for unlabelled (real) samples, replaces frame 2 by an affine-warped, re-lit copy of frame 1 with
known flow, so the contrastive (and optionally flow/validity) terms have ground-truth positives on real pixels."""
import math
import torch
import torch.nn.functional as F


def to_grey(img, mode='luma'):
    if mode == 'green':
        g = img[:, 1:2]
    else:
        g = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]
    return g.expand(-1, 3, -1, -1)


@torch.no_grad()
def photometric(batch, cfg, gen=None):
    a = cfg.aug
    x1, x2 = batch['img1'].float(), batch['img2'].float()
    B, dev = x1.shape[0], x1.device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    gain = torch.exp((r(B, 1, 1, 1) - 0.5) * 0.8)
    gamma = torch.exp((r(B, 1, 1, 1) - 0.5) * 0.7)
    cg = torch.exp((r(B, 3, 1, 1) - 0.5) * 0.3)
    outs = []
    for x in (x1, x2):
        if not a.photometric:
            outs.append(x)
            continue
        g2 = gain * torch.exp((r(B, 1, 1, 1) - 0.5) * 0.1)          # exposure change between the two frames
        y = (x.clamp(1e-4, 1) ** gamma) * g2 * cg
        y = y + torch.randn(y.shape, device=dev, generator=gen) * (a.noise * r(B, 1, 1, 1))
        outs.append(y)
    if a.photometric and a.blur_p > 0:
        k = torch.tensor([0.25, 0.5, 0.25], device=dev)
        sel = (r(B) < a.blur_p).view(B, 1, 1, 1)
        for i in range(2):
            y = outs[i]
            yb = F.conv2d(F.pad(y, (1, 1, 0, 0), mode='replicate').view(B * 3, 1, y.shape[2], -1), k.view(1, 1, 1, 3))
            yb = F.conv2d(F.pad(yb, (0, 0, 1, 1), mode='replicate'), k.view(1, 1, 3, 1)).view_as(y)
            outs[i] = torch.where(sel, yb, y)
    u = r(B).view(B, 1, 1, 1)
    for i in range(2):
        y = outs[i].clamp(0, 1)
        y = torch.where(u < a.grey_p, to_grey(y, 'luma'), y)
        y = torch.where((u >= a.grey_p) & (u < a.grey_p + a.green_p), to_grey(y, 'green'), y)
        outs[i] = y
    batch['img1'], batch['img2'] = outs
    return batch


@torch.no_grad()
def selfsup_pairs(batch, cfg, gen=None):
    """samples with no flow label: img2 := affine warp of img1 (or of img2, p=0.5), flow/status known."""
    av = batch['avail']
    sel = ~av['flow']
    av['corr'] = av['flow'].clone()
    keep = float(cfg.data.get('real_true_frac', 0.0))
    av['photo'] = torch.zeros_like(sel)
    if keep > 0 and sel.any():                     # keep a share of the unlabelled pairs as true pairs (photometric loss, real pose)
        true_pair = sel & (torch.rand(sel.shape, device=sel.device, generator=gen) < keep)
        av['photo'] = true_pair
        sel = sel & ~true_pair
        if not cfg.data.get('real_labels', False):
            for k in ('pose', 'gravity'):
                av[k] = av[k] & ~true_pair
    if not sel.any():
        return batch
    idx = sel.nonzero()[:, 0]
    n = idx.numel()
    dev = batch['img1'].device
    r = lambda *s: torch.rand(*s, device=dev, generator=gen)
    src = torch.where((r(n) < 0.5).view(n, 1, 1, 1), batch['img1'][idx], batch['img2'][idx]).float()
    _, _, H, W = src.shape
    ang = (r(n) - 0.5) * 2 * math.radians(6)
    sc = torch.exp((r(n) - 0.5) * 0.16)
    tx, ty = (r(n) - 0.5) * 2 * 16, (r(n) - 0.5) * 2 * 12
    cx, cy = (W - 1) / 2, (H - 1) / 2
    ys, xs = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    c, s = (torch.cos(ang) * sc).view(n, 1, 1), (torch.sin(ang) * sc).view(n, 1, 1)
    # forward map p2 = A (p1 - c) + c + t ; inverse used to render img2
    fx = c * (xs - cx) - s * (ys - cy) + cx + tx.view(n, 1, 1)
    fy = s * (xs - cx) + c * (ys - cy) + cy + ty.view(n, 1, 1)
    det = (c * c + s * s)
    qx, qy = xs - cx - tx.view(n, 1, 1), ys - cy - ty.view(n, 1, 1)
    ix = (c * qx + s * qy) / det + cx
    iy = (-s * qx + c * qy) / det + cy
    g = torch.stack([ix / (W - 1) * 2 - 1, iy / (H - 1) * 2 - 1], -1)
    img2 = F.grid_sample(src, g, mode='bilinear', padding_mode='border', align_corners=True)
    flow = torch.stack([fx - xs, fy - ys], 1)
    oof = (fx < 0) | (fx > W - 1) | (fy < 0) | (fy > H - 1)
    batch['img1'] = batch['img1'].float().index_copy(0, idx, src)
    batch['img2'] = batch['img2'].float().index_copy(0, idx, img2)
    batch['flow'] = batch['flow'].float().index_copy(0, idx, flow)
    batch['status'] = batch['status'].long().index_copy(0, idx, torch.where(oof, 3, 0))
    av['corr'] = av['corr'] | sel
    for k in ('pose', 'gravity'):                  # the warped pair no longer matches the true pair's pose label
        if k in av:
            av[k] = av[k] & ~sel
    if cfg.loss.selfsup_flow:
        av['flow'] = av['flow'] | sel
        av['status'] = av['status'] | sel
    batch['selfsup'] = sel
    return batch
