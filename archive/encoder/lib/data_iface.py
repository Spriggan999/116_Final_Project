"""Thin bridge between the trainers and the data. Owner: encteacher.
The only real loader is enc/lib/dataset.py (encdata); this file maps its batches onto the internal field names
documented in lib/synth.py and applies GPU-side augmentation. No file reading happens here."""
import torch
from lib.augment import photometric, selfsup_pairs, to_grey
from lib.synth import SynthLoader


def make_loader(cfg, split, train, device='cuda', seed=0, n_batches=None):
    d = cfg.data
    if d.kind == 'synth':
        base = {'train': 0, 'val': 10 ** 6, 'test': 2 * 10 ** 6}.get(split, 3 * 10 ** 6)
        return SynthLoader(d.batch_size, d.height, d.width, device, seed=base + seed,
                           n_fixed=(d.overfit_n // d.batch_size if d.overfit_n else 0) if train else (n_batches or 20),
                           n_batches=n_batches or (10 ** 9 if train else 20), with_real=d.get('synth_real', True))
    from lib.adapter import make_real_loader
    return make_real_loader(cfg, split, train, seed=seed, n_batches=n_batches)


def to_device(batch, device):
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        elif isinstance(v, dict):
            out[k] = {kk: vv.to(device, non_blocking=True) if torch.is_tensor(vv) else vv for kk, vv in v.items()}
        else:
            out[k] = v
    return out


@torch.no_grad()
def prepare(batch, cfg, device='cuda', train=True, colour='rgb', gen=None):
    """device transfer, float images, self-supervised pairs for unlabelled samples, photometric augmentation.
    colour: 'rgb' (as loaded) | 'grey' (luma replicated to 3 channels) | 'green' -- used by evaluation."""
    b = to_device(batch, device)
    if cfg.data.kind != 'synth':
        from lib.adapter import adapt
        b = adapt(b, cfg)
    for k in ('img1', 'img2'):
        if b[k].dtype == torch.uint8:
            b[k] = b[k].float() / 255.0
    b['avail'] = {k: v.clone() for k, v in b['avail'].items()}
    if train:
        b = selfsup_pairs(b, cfg, gen)          # unlabelled (real) samples: warped pair with known flow
        b = photometric(b, cfg, gen)            # photometric part only if cfg.aug.photometric; grey replication always
    if colour != 'rgb':
        b['img1'], b['img2'] = to_grey(b['img1'], 'green' if colour == 'green' else 'luma'), to_grey(b['img2'], 'green' if colour == 'green' else 'luma')
    return b
