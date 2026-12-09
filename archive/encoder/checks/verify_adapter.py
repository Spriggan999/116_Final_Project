"""Numerical check of the label conventions after lib/adapter.py (run after any FORMAT/loader change). Owner: encteacher.
  flow:    warping frame 2 back by the flow must reduce the photometric error on VALID pixels
  pose:    flow recomputed from depth + (R, t) + K must match the flow label (checks z-depth, T convention, K)
  normals: must face the camera (n . ray < 0); normals from depth must agree
  gravity: floor/ground normals must be anti-parallel to gravity (gravity = down)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib, torch, torch.nn.functional as F
from lib.config import load_config
from lib.adapter import finalize_cfg
from lib.data_iface import make_loader, prepare
from lib.model import ray_map

def main():
    cfg = finalize_cfg(load_config(None, ['data.kind=real', 'data.batch_size=32', 'data.workers=6', 'data.index=' + (sys.argv[1] if len(sys.argv) > 1 else 'smoke')] + sys.argv[2:]))
    dev = 'cuda'
    acc = {}
    def add(dom, k, v, n=1):
        for g in ('all', dom):
            a = acc.setdefault((g, k), [0.0, 0]); a[0] += float(v) * n; a[1] += n
    for i, raw in enumerate(make_loader(cfg, 'train', True, dev, seed=1)):
        if i >= 6: break
        b = prepare(raw, cfg, dev, train=False)
        B, _, H, W = b['img1'].shape
        v, u = torch.meshgrid(torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float(), indexing='ij')
        K = b['K']
        fx, fy, cx, cy = [K[:, j].view(B, 1, 1) for j in range(4)]
        for k in range(B):
            dom = cfg.data.domains[int(b['domain'][k])]
            if b.get('selfsup') is not None and b['selfsup'][k]:
                add(dom, 'n_unlabelled', 1); continue
            add(dom, 'n', 1)
            add(dom, 'gap', float(b['gap'][k]))
            val = (b['status'][k] == 0)
            if b['avail']['flow'][k] and val.any():
                g = torch.stack([(u + b['flow'][k, 0]) / (W - 1) * 2 - 1, (v + b['flow'][k, 1]) / (H - 1) * 2 - 1], -1)[None]
                w = F.grid_sample(b['img2'][k:k + 1], g, align_corners=True)[0]
                add(dom, 'photo_err_warped', (w - b['img1'][k]).abs().mean(0)[val].mean())
                add(dom, 'photo_err_unwarped', (b['img2'][k] - b['img1'][k]).abs().mean(0)[val].mean())
                add(dom, 'flow_mag', b['flow'][k].norm(dim=0)[val].mean())
                add(dom, 'valid_frac', val.float().mean())
            d = b['depth'][k, 0]
            vd = (d > 0) & val
            if b['avail']['pose'][k] and b['avail']['depth'][k] and b['avail']['flow'][k] and vd.any():
                X1 = torch.stack([(u - cx[k]) / fx[k] * d, (v - cy[k]) / fy[k] * d, d], -1)            # frame-1 points
                X2 = torch.einsum('ji,hwj->hwi', b['R'][k], X1 - b['t'][k])                             # X2 = R^T (X1 - t)
                u2 = fx[k] * X2[..., 0] / X2[..., 2].clamp(min=1e-3) + cx[k]
                v2 = fy[k] * X2[..., 1] / X2[..., 2].clamp(min=1e-3) + cy[k]
                e = torch.sqrt((u2 - u - b['flow'][k, 0]) ** 2 + (v2 - v - b['flow'][k, 1]) ** 2)[vd]
                add(dom, 'flow_vs_depthpose_epe_median', e.median())
                # wrong-convention alternative for contrast: inverse pose
                X2b = torch.einsum('ij,hwj->hwi', b['R'][k], X1) + b['t'][k]
                u2b = fx[k] * X2b[..., 0] / X2b[..., 2].clamp(min=1e-3) + cx[k]; v2b = fy[k] * X2b[..., 1] / X2b[..., 2].clamp(min=1e-3) + cy[k]
                add(dom, 'flow_vs_INVERSE_pose_epe_median', torch.sqrt((u2b - u - b['flow'][k, 0]) ** 2 + (v2b - v - b['flow'][k, 1]) ** 2)[vd].median())
                add(dom, 't_norm_m', b['t'][k].norm()); 
            n = b['normals'][k]
            vn = n.norm(dim=0) > 0.5
            if b['avail']['normals'][k] and vn.any():
                rays = ray_map(K[k:k + 1], H, W, H, W)[0]
                add(dom, 'normals_facing_camera_frac', ((n * rays).sum(0) < 0)[vn].float().mean())
                if b['avail']['gravity'][k] and b['avail']['sem'][k]:
                    fl = vn & ((b['sem'][k] == cfg.data.classes.index('floor')) | (b['sem'][k] == cfg.data.classes.index('ground')))
                    if fl.sum() > 200:
                        add(dom, 'floor_normal_dot_gravity', (n * b['gravity'][k].view(3, 1, 1)).sum(0)[fl].mean())
            if b['avail']['gravity'][k]:
                add(dom, 'gravity_y_component(down=+)', b['gravity'][k, 1]); add(dom, 'gravity_norm', b['gravity'][k].norm())
            if b['avail']['depth'][k]:
                vv = d > 0
                add(dom, 'depth_valid_frac', vv.float().mean())
                if vv.any(): add(dom, 'depth_median_m', d[vv].median())
            if b['avail']['sem'][k]:
                add(dom, 'sem_labelled_frac', (b['sem'][k] != cfg.data.sem_ignore).float().mean()); add(dom, 'sky_frac', (b['sem'][k] == cfg.data.sky_id).float().mean())
            if b['avail']['inst'][k]:
                add(dom, 'n_instances', len(torch.unique(b['inst'][k])) - 1)
    doms = ['all'] + list(cfg.data.domains)
    keys = []
    for (g, k) in acc:
        if k not in keys: keys.append(k)
    print(f'{"":36s}' + ''.join(f'{d:>11s}' for d in doms))
    for k in keys:
        print(f'{k:36s}' + ''.join((f'{acc[(d, k)][0] / acc[(d, k)][1]:11.3f}' if (d, k) in acc else f'{"-":>11s}') for d in doms))
    print('avail example', {k: v.tolist()[:8] for k, v in b['avail'].items()})


if __name__ == '__main__':
    main()
