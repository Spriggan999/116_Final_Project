"""Image panels for W&B (numpy + cv2 only). Owner: encteacher."""
import numpy as np
import cv2
import torch
from lib.losses import thing_instances


def flow_to_rgb(flow, max_mag=None):
    """flow [2,H,W] tensor/array -> uint8 RGB (HSV wheel)"""
    f = flow.detach().float().cpu().numpy() if torch.is_tensor(flow) else flow
    mag = np.hypot(f[0], f[1])
    ang = np.arctan2(f[1], f[0])
    mm = max_mag if max_mag else max(np.percentile(mag, 99), 2.0)
    hsv = np.zeros(f.shape[1:] + (3,), np.uint8)
    hsv[..., 0] = ((ang + np.pi) / (2 * np.pi) * 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = (np.clip(mag / mm, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def cmap(x, lo, hi, invalid=None, which=cv2.COLORMAP_TURBO):
    x = x.detach().float().cpu().numpy() if torch.is_tensor(x) else x
    y = np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
    out = cv2.cvtColor(cv2.applyColorMap((y * 255).astype(np.uint8), which), cv2.COLOR_BGR2RGB)
    if invalid is not None:
        out[invalid] = 0
    return out


_PAL = (np.random.RandomState(7).rand(4096, 3) * 200 + 55).astype(np.uint8)
_PAL[0] = (20, 20, 20)


def labels_to_rgb(lab, ignore=None):
    lab = lab.detach().cpu().numpy() if torch.is_tensor(lab) else lab
    out = _PAL[(lab.astype(np.int64) * 2654435761 % 4095 + 1) * (lab != 0)] if lab.max() > 4000 else _PAL[np.clip(lab, 0, 4095) + 1]
    if ignore is not None:
        out = out.copy(); out[lab == ignore] = 0
    return out


def normals_to_rgb(n, invalid=None):
    n = n.detach().float().cpu().numpy() if torch.is_tensor(n) else n
    out = (np.clip(np.stack([n[0], -n[1], -n[2]], -1) * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)
    if invalid is not None:
        out[invalid] = 0
    return out


def _tile(img, text):
    img = np.array(img, dtype=np.uint8, order='C', copy=True)
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


@torch.no_grad()
def make_panels(batch, out, cfg, n=4):
    """list of uint8 RGB panels (one per sample): 3 rows x 6 tiles, label next to prediction"""
    panels = []
    B = batch['img1'].shape[0]
    av = batch['avail']
    # one labelled sample per domain first, then one unlabelled (real) sample, then the rest
    lab = [i for i in range(B) if bool(av['flow'][i])]
    unl = [i for i in range(B) if not bool(av['flow'][i])]
    seen, first, rest = set(), [], []
    for i in lab:
        d = int(batch['domain'][i])
        (first if d not in seen else rest).append(i)
        seen.add(d)
    order = (first[:max(n - 1, 1)] + unl[:1] + rest + unl[1:])[:n] if unl else (first + rest)[:n]
    for b in order:
        u8 = lambda x: (x[b].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        H, W = batch['img1'].shape[-2:]
        blank = np.zeros((H, W, 3), np.uint8)
        gtf = torch.nan_to_num(batch['flow'][b].float(), 0.0, 0.0, 0.0)
        hasf = bool(av['flow'][b])
        mm = float(max(np.percentile(gtf.norm(dim=0).cpu().numpy(), 99), 1.0)) if hasf else None
        st = batch['status'][b]
        epe = (out['flow'][b].float() - gtf).norm(dim=0)
        row1 = [_tile(u8(batch['img1']), 'frame 1 / ' + cfg.data.domains[int(batch['domain'][b])]), _tile(u8(batch['img2']), 'frame 2'),
                _tile(flow_to_rgb(gtf, mm) if hasf else blank, 'flow label' if hasf else 'flow label: unavailable'),
                _tile(flow_to_rgb(out['flow'][b], mm), 'flow pred'),
                _tile(cmap(epe, 0, 5, invalid=(st != 0).cpu().numpy()) if hasf else blank, 'flow error 0-5 px' if hasf else 'flow error: unavailable'),
                _tile(cmap(torch.exp(out['flow_logsig'][b, 0].float()), 0, 5), 'flow sigma 0-5 px')]
        d = batch['depth'][b, 0].float()
        vd = (d > cfg.data.min_depth) & (d < cfg.data.max_depth) & av['depth'][b]
        has_d = bool(vd.any())
        inv = lambda x: 1.0 / x.clamp(min=1e-3)
        hi = float(inv(d)[vd].quantile(0.98)) if has_d else 2.0
        pm = torch.exp(out['depth_log'][b, 0].float())
        pr = out['depth_rel'][b, 0].float()
        if has_d:
            pr = pr + torch.median((torch.log(d.clamp(min=1e-3)) - pr)[vd])
        row2 = [_tile(cmap(inv(d), 0, hi, invalid=(~vd).cpu().numpy()) if has_d else blank, 'inv depth label' if has_d else 'depth label: unavailable'),
                _tile(cmap(inv(pm), 0, hi), 'metric depth pred'),
                _tile(cmap(inv(torch.exp(pr)), 0, hi), 'rel depth pred (aligned)' if has_d else 'rel depth pred'),
                _tile(cmap(torch.exp(out['depth_logsig'][b, 0].float()), 0, 0.5), 'depth sigma 0-0.5 (log)'),
                _tile(normals_to_rgb(batch['normals'][b], invalid=(batch['normals'][b].float().norm(dim=0) < 0.5).cpu().numpy()) if av['normals'][b] else blank, 'normals label' if av['normals'][b] else 'normals label: unavailable'),
                _tile(normals_to_rgb(out['normals'][b]), 'normals pred')]
        cen = torch.sigmoid(out['inst_center'][b, 0].float())
        row3 = [_tile(labels_to_rgb(batch['sem'][b], cfg.data.sem_ignore) if av['sem'][b] else blank, 'semantic label' if av['sem'][b] else 'semantic label: unavailable'),
                _tile(labels_to_rgb(out['sem'][b].argmax(0)), 'semantic pred'),
                _tile(labels_to_rgb(thing_instances(batch, cfg)[b]) if av['inst'][b] else blank, 'instance label (things)' if av['inst'][b] else 'instance label: unavailable'),
                _tile(np.maximum(flow_to_rgb(out['inst_offset'][b], 40.0) // 2, cmap(cen, 0, 1, which=cv2.COLORMAP_HOT) * (cen > 0.2).cpu().numpy()[..., None]), 'inst offset + centres'),
                _tile(labels_to_rgb(st) if av['status'][b] else blank, 'flow status label' if av['status'][b] else 'status label: unavailable'),
                _tile(np.concatenate([labels_to_rgb(out['status'][b].argmax(0))[:, :W // 2],
                                      cmap(torch.sigmoid(out['kp'][b, 0].float()), 0, 1, which=cv2.COLORMAP_VIRIDIS)[:, W // 2:]], 1), 'status pred | keypoint score')]
        panels.append(np.concatenate([np.concatenate(r, 1) for r in (row1, row2, row3)], 0))
    return panels
