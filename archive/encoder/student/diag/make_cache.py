"""Fixed diagnostic pair cache for cheap student experiments (CPU loader, no GPU).
    $PY student/diag/make_cache.py OUT.pt SPLIT N [gaps=1,2,4]
Images kept at 320x240 uint8 (the student's own reader subsamples them exactly like the wasm kernel);
labels pooled to 80x60: flow (valid-masked mean, full-res px), flow-valid fraction, log depth (valid-masked mean), metric flag,
domain id, source, gap, K. Uses the pinned main snapshot, no augmentation, no crop.
"""
import sys, os, time
E = '/var/tmp/realism-94445/enc'
sys.path.insert(0, E); sys.path.insert(0, E + '/student')
import numpy
assert tuple(int(x) for x in numpy.__version__.split('.')[:2]) >= (2, 3), numpy.__version__
import torch
import torch.nn.functional as F
from lib.config import load_config
from lib.data_iface import make_loader, prepare
from lib.losses import flow_valid, valid_depth
from lib.adapter import finalize_cfg


def main():
    out, split, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    gaps = sys.argv[4] if len(sys.argv) > 4 else '1,2,4'
    torch.set_num_threads(4)
    cfg = finalize_cfg(load_config(E + '/student/configs/student-S1-main-g-v1.yaml',
                                   ['data.real_frac=0', 'data.loader_aug=none', 'data.crop_scale=[1.0,1.0]', 'data.batch_size=32',
                                    'data.workers=6', f'data.gaps=[{gaps}]', f'data.eval_gaps=[{gaps}]'] + (['data.loader_aug=full', 'data.crop_scale=[1.0,1.3]'] if os.environ.get('DIAG_AUG') else [])))
    train = split == 'train'
    ld = make_loader(cfg, split, train=train, device='cpu', seed=777, n_batches=(N + 31) // 32)
    C = {k: [] for k in ('img1', 'img2', 'K', 'flow', 'fvalid', 'dlog', 'dvalid', 'metric', 'domain', 'gap', 'heldout')}
    src = []
    n, t0 = 0, time.time()
    for raw in ld:
        b = prepare(raw, cfg, 'cpu', train=False)
        B = b['img1'].shape[0]
        vf = flow_valid(b).float()                                   # [B,1,H,W] or [B,H,W]
        if vf.dim() == 3: vf = vf.unsqueeze(1)
        fl = torch.nan_to_num(b['flow'].float(), 0.0, 0.0, 0.0) * vf
        sv = F.avg_pool2d(vf, 4)
        C['flow'].append((F.avg_pool2d(fl, 4) / sv.clamp(min=1e-6)).half())
        C['fvalid'].append(sv.half())
        vd = valid_depth(b, cfg).float()
        gl = torch.log(b['depth'].float().clamp(min=1e-3)) * vd
        dv = F.avg_pool2d(vd, 4)
        C['dlog'].append((F.avg_pool2d(gl, 4) / dv.clamp(min=1e-6)).half())
        C['dvalid'].append(dv.half())
        C['metric'].append(b['avail']['metric'].bool() & b['avail']['depth'].bool())
        C['img1'].append((b['img1'] * 255).round().to(torch.uint8)); C['img2'].append((b['img2'] * 255).round().to(torch.uint8))
        C['K'].append(b['K'].float()); C['domain'].append(b['domain']); C['heldout'].append(b['heldout'])
        g = b['gap']; C['gap'].append(torch.as_tensor(g).view(-1))
        src += list(b.get('source', ['?'] * B))
        n += B
        if n >= N: break
    D = {k: torch.cat(v)[:N] for k, v in C.items()}
    D['source'] = src[:N]
    D['domains'] = list(cfg.data.domains)
    torch.save(D, out)
    print(f'{split}: {len(D["source"])} pairs in {time.time() - t0:.0f}s -> {out}; domains', torch.bincount(D['domain']).tolist(), 'gaps', torch.bincount(D['gap']).tolist())


if __name__ == '__main__':
    main()
