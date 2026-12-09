"""Maps batches of enc/lib/dataset.py (encdata, FORMAT.md) onto the internal names of lib/synth.py. Owner: encteacher.
No file reading here: loaders come from dataset.make_loader.

Loader -> internal:
  img0, img1            -> img1, img2          (frame pair, float 0..1)
  K[:, 0]               -> K                   (fx, fy, cx, cy of the first frame)
  T_1_0 (X_c1 = T X_c0) -> R, t                (pose of the second camera in the first: X_first = R X_second + t)
  fstat                 -> status              (0 VALID .. 4 OCCLUDED; 255 = no label -> ignored)
  normals * normals_valid, depth, flow, sem, inst, gravity, domain, heldout, gap unchanged
  avail [B,9] (depth, normals, flow, fstat, sem, inst, pose, gravity, metric) -> dict of bool [B] (+ 'status', 'metric')
  source (index)        -> source (list of names, for per-source metrics)
"""
import os
import sys
import torch

_LIB = os.path.dirname(os.path.abspath(__file__))


def _ds():
    if _LIB not in sys.path:
        sys.path.insert(1, _LIB)
    import dataset as D
    return D


def finalize_cfg(cfg):
    """fill dataset constants into cfg.data (classes, ignore id, sky id, domains)"""
    if cfg.data.kind == 'synth':
        return cfg
    D = _ds()
    cfg.data.n_sem, cfg.data.sem_ignore, cfg.data.sky_id = int(D.NUM_CLASSES), int(D.IGNORE), int(D.SKY)
    cfg.data.domains = list(D.DOMAINS)
    cfg.data.classes = list(D.CLASSES)
    cfg.data.n_status = 5
    things = ['trunk', 'rock', 'rack_shelf', 'box_pallet', 'seat', 'table_cabinet', 'door_window', 'structure', 'vehicle',
              'person_animal', 'lamp', 'appliance', 'small_object']
    cfg.data.thing_ids = [cfg.data.classes.index(c) for c in things if c in cfg.data.classes]
    if not cfg.data.get('sources'):
        names = []
        for ix in [cfg.data.get('index', 'smoke')] + ([cfg.data.get('real_index', 'real')] if cfg.data.get('real_frac', 0) > 0 else []):
            try:
                names += [s for s in D.load_index(ix)['sources'] if s not in names]
            except Exception:
                pass
        cfg.data.sources = names
    return cfg


class _Mixed:
    """labelled batches + a fixed share of unlabelled real pairs, concatenated"""
    def __init__(self, a, b, n_batches=None):
        self.a, self.b, self.n = a, b, n_batches

    def __iter__(self):
        ib = iter(self.b)
        for i, x in enumerate(self.a):
            if self.n and i >= self.n:
                return
            try:
                y = next(ib)
            except StopIteration:
                ib = iter(self.b)
                y = next(ib)
            out = {}
            for k, v in x.items():
                if k not in y:
                    continue
                out[k] = torch.cat([v, y[k]], 0) if torch.is_tensor(v) else list(v) + list(y[k])
            yield out


class _Named:
    """attaches the dataset's source-name table to each batch and limits the number of batches"""
    def __init__(self, dl, n_batches=None):
        self.dl, self.n = dl, n_batches
        self.names = list(dl.dataset.sources)

    def __iter__(self):
        for i, b in enumerate(self.dl):
            if self.n and i >= self.n:
                return
            b['source'] = [self.names[j] for j in b['source'].tolist()]
            yield b


def make_real_loader(cfg, split, train, seed=0, n_batches=None):
    D = _ds()
    d = cfg.data
    kw = dict(d.get('loader') or {})
    size = (d.height, d.width)
    bs = d.batch_size
    n_real = int(round(bs * d.get('real_frac', 0.0))) if train else 0
    index = d.get('index', 'smoke')
    if train:
        args = dict(size=size, batch_size=bs - n_real, workers=d.workers, balance=d.get('balance', 'domain'), seed=seed,
                    aug=d.get('loader_aug', 'none'), crop_scale=tuple(d.get('crop_scale', (1.0, 1.0))), grey_p=0.0,
                    gaps=tuple(d.get('gaps', (1, 2, 4))), domains=d.get('train_domains'), max_clips=d.get('max_clips') or None)
        args.update(kw)
        if d.get('overfit_n'):
            args.update(balance=None, shuffle=False, epoch_len=d.overfit_n, aug='none', crop_scale=(1.0, 1.0), workers=min(d.workers, 2))
            args['max_clips'] = max(1, d.overfit_n // 2)
            args['gaps'] = (2,)
        # v3: oversample given sources by mixing in a second loader restricted to them (boost_frac of the batch)
        n_boost = int(round(bs * float(d.get('boost_frac', 0.0)))) if d.get('boost_sources') and not d.get('overfit_n') else 0
        if n_boost:
            args['batch_size'] = bs - n_real - n_boost
        lab = _Named(D.make_loader(index, split, **args))
        if n_boost:
            bargs = dict(args, batch_size=n_boost, sources=list(d.boost_sources), balance='source', seed=seed + 7,
                         workers=max(2, d.workers // 2), domains=None)
            lab = _Mixed(lab, _Named(D.make_loader(index, split, **bargs)))
        if n_real == 0:
            return lab
        rkw = dict(size=size, batch_size=n_real, workers=max(2, d.workers // 4), seed=seed + 1, gaps=tuple(d.get('gaps', (1, 2, 4))),
                   aug='light' if d.get('loader_aug', 'none') != 'none' else 'none', grey_p=0.0)
        real = _Named(D.make_loader(d.get('real_index', 'real'), 'train', **rkw))
        return _Mixed(lab, real)
    # evaluation: fixed pseudo-random subset, spread over clips/domains, no augmentation
    n = (n_batches or 20) * bs
    args = dict(size=size, batch_size=bs, workers=min(d.workers, 6), balance=None, shuffle=True, epoch_len=n, seed=12345,
                aug='none', crop_scale=(1.0, 1.0), grey_p=0.0, gaps=tuple(d.get('eval_gaps', d.get('gaps', (1, 2, 4)))), drop_last=False)
    if split == 'heldout':
        args.update(include_heldout=True)
    if d.get('eval_balance', 'domain'):
        args.update(balance=d.get('eval_balance', 'domain'), class_boost=False)
    ix = index
    if split.startswith('real'):              # 'real-val': the unlabelled real pairs (pose only)
        ix, split = d.get('real_index', 'real'), split.split('-', 1)[1] if '-' in split else 'val'
    return _Named(D.make_loader(ix, split, **args), n_batches)


def adapt(b, cfg):
    """loader batch (already on the device) -> internal batch"""
    if 'status' in b and 'img2' in b and 'fstat' not in b:
        return b
    o = {}
    o['img1'], o['img2'] = b['img0'], b['img1']
    o['K'] = b['K'][:, 0].float()
    T = b['T_1_0'].float()
    R10, t10 = T[:, :3, :3], T[:, :3, 3]
    o['R'] = R10.transpose(1, 2)
    o['t'] = -torch.einsum('bji,bj->bi', R10, t10)
    o['depth'] = b['depth'].float()
    # forest backdrop is labelled sky but has a (fake, finite) depth: no depth supervision on sky pixels
    o['depth'] = torch.where((b['sem'] == cfg.data.sky_id).unsqueeze(1), torch.zeros_like(o['depth']), o['depth'])
    o['normals'] = b['normals'].float() * b['normals_valid'].unsqueeze(1)
    o['flow'] = b['flow'].float()
    o['status'] = b['fstat'].long()
    o['sem'], o['inst'] = b['sem'].long(), b['inst'].long()
    o['gravity'] = b['gravity'].float()
    o['domain'] = b['domain'].long()
    o['heldout'] = b['heldout'].bool()
    o['gap'] = b['gap']
    if isinstance(b.get('source'), (list, tuple)):
        o['source'] = list(b['source'])
    D = _ds()
    av = b['avail'].bool()
    names = list(D.AVAIL)
    a = {n: av[:, i] for i, n in enumerate(names)}
    o['avail'] = {'depth': a['depth'], 'normals': a['normals'], 'flow': a['flow'], 'status': a['fstat'], 'sem': a['sem'],
                  'inst': a['inst'], 'pose': a['pose'], 'gravity': a['gravity'], 'metric': a.get('metric', a['depth'])}
    o['grey'] = b.get('grey')
    return o
