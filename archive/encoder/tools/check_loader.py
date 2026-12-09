"""enc/tools/check_loader.py (encdata): numerical consistency of what the LOADER returns (after crop/resize/augmentation).
usage: check_loader.py [index] [--panel out.png]
For several configurations: flow vs flow recomputed from the returned depth + K + T_1_0 (VALID px), photometric warp check,
normals vs normals from the returned depth, derived flow (gap 2/4 path) vs renderer flow on gap 1, status agreement."""
import sys, argparse, json
import numpy as np, cv2, torch
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import dataset as D, shardio as S
ap = argparse.ArgumentParser(); ap.add_argument('index', nargs='?', default='smoke'); ap.add_argument('--panel', default=''); ap.add_argument('--n', type=int, default=150)
ap.add_argument('--json', default=''); a = ap.parse_args()
torch.set_num_threads(2)
res = {}
for name, kw in [('native 240x320', dict(size=(240, 320), crop_scale=(1.0, 1.0))), ('half 120x160', dict(size=(120, 160), crop_scale=(1.0, 1.0))),
                 ('crop 1-1.5 240x320', dict(size=(240, 320), crop_scale=(1.0, 1.5))), ('crop 1.2-2 96x128', dict(size=(96, 128), crop_scale=(1.2, 2.0)))]:
    for flow_mode in ('auto', 'derived'):
        ds = D.EncDataset(a.index, 'train', domains=['room', 'warehouse', 'forest'], gaps=(1,), aug='none', flow=flow_mode, seed=1, **kw)
        ds.aug.level = 'none'
        rng = np.random.default_rng(0); R = {k: [] for k in ['geo', 'photo_w', 'photo_0', 'nrm', 'grav', 'valid']}
        ref = D.EncDataset(a.index, 'train', domains=['room', 'warehouse', 'forest'], gaps=(1,), aug='none', flow='auto', seed=1, **kw) if flow_mode == 'derived' else None
        agree = []
        for i in rng.choice(len(ds), a.n, replace=False):
            b = ds[int(i)]
            K = b['K'].numpy(); d = b['depth'][0].numpy(); fl = b['flow'].numpy().transpose(1, 2, 0); st = b['fstat'].numpy()
            gf, gs = S.flow_from_depth(d, K[0], K[1], b['T_1_0'].numpy())
            v = st == 0
            if v.sum() < 50:
                continue
            R['geo'].append(np.median(np.linalg.norm(fl - gf, axis=-1)[v])); R['valid'].append(v.mean())
            i0 = b['img0'].numpy().transpose(1, 2, 0) * 255; i1 = b['img1'].numpy().transpose(1, 2, 0) * 255
            u, vv = S.pixel_grid(*d.shape)
            w1 = cv2.remap(np.ascontiguousarray(i1), u + fl[..., 0], vv + fl[..., 1], cv2.INTER_LINEAR)
            R['photo_w'].append(np.abs(i0 - w1).mean(-1)[v].mean()); R['photo_0'].append(np.abs(i0 - i1).mean(-1)[v].mean())
            n = b['normals'].numpy().transpose(1, 2, 0); nv = b['normals_valid'].numpy()
            dn, dv = S.normals_from_depth(d, K[0])
            lap = np.abs(cv2.Laplacian(np.log(np.maximum(d, 1e-3)), cv2.CV_32F, ksize=3))
            m = nv & dv & (cv2.dilate((lap > 0.01).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
            if m.sum() > 50:
                R['nrm'].append(np.median(np.degrees(np.arccos(np.clip((n * dn).sum(-1), -1, 1)))[m]))
            g = b['gravity'].numpy(); up = nv & ((n @ -g) > np.cos(np.radians(10)))
            if up.sum() > 100:
                R['grav'].append(np.median(np.degrees(np.arccos(np.clip(n[up] @ -g, -1, 1)))))
            if ref is not None:
                rb = ref[int(i)]; rst = rb['fstat'].numpy(); rfl = rb['flow'].numpy().transpose(1, 2, 0)
                both = (rst == 0) & (st == 0)
                agree.append(((rst == st).mean(), (rst == 0).mean(), ((rst == 0) == (st == 0)).mean(), float(np.median(np.linalg.norm(rfl - fl, axis=-1)[both])) if both.sum() > 50 else np.nan))
        key = f'{name} / flow={flow_mode}'
        res[key] = {k: round(float(np.mean(v)), 4) for k, v in R.items() if v}
        if agree:
            ag = np.array(agree)
            res[key].update(status_agree=round(float(ag[:, 0].mean()), 4), valid_agree=round(float(ag[:, 2].mean()), 4), derived_vs_renderer_px=round(float(np.nanmean(ag[:, 3])), 4))
        print(key, res[key], flush=True)
if a.json:
    open(a.json, 'w').write(json.dumps(res, indent=1))
