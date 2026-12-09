"""Config: yaml -> nested attribute dict with defaults. Owner: encteacher."""
import copy, yaml


class AD(dict):
    """dict with attribute access (nested)."""
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

    def __setattr__(self, k, v):
        self[k] = v

    def get_path(self, path, default=None):
        cur = self
        for p in path.split('.'):
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur


def to_ad(d):
    if isinstance(d, dict):
        return AD({k: to_ad(v) for k, v in d.items()})
    if isinstance(d, list):
        return [to_ad(v) for v in d]
    return d


def to_plain(d):
    if isinstance(d, dict):
        return {k: to_plain(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [to_plain(v) for v in d]
    return d


DEFAULTS = {
    'name': 'teacher-s-v1',
    'group': 'teacher',
    'seed': 0,
    'data': {
        'kind': 'synth',            # synth | real
        'height': 240, 'width': 320,
        'batch_size': 32,
        'workers': 8,
        'n_sem': 4,                 # semantic classes (set from FORMAT.md)
        'n_status': 5,              # flow status classes
        'sem_ignore': 255,
        'sky_id': 0,                # semantic id of sky (-1: no sky label)
        'thing_ids': [3],           # semantic classes whose instances get centre/offset targets (set from the taxonomy for real data)
        'domains': ['rooms', 'warehouse', 'forest', 'real'],
        'train_split': 'train', 'val_split': 'val',
        'max_depth': 80.0, 'min_depth': 0.05,
        'overfit_n': 0,             # >0: train on the first N samples only
        'real_frac': 0.0,           # fraction of each batch from unlabelled real pairs
        'loader': {},               # extra kwargs passed to enc/lib/dataset.py make_loader
        'index': 'smoke', 'real_index': 'real', 'balance': 'domain', 'gaps': [1, 2, 4],
        'loader_aug': 'full',       # encdata's sensor-layer augmentation in the workers (none | light | full)
        'crop_scale': [1.0, 1.5],   # random zoom-in crop (intrinsics follow)
        'max_clips': 0,
        'real_true_frac': 0.0,      # share of unlabelled real pairs kept as true pairs (photometric loss; needs loss.w.photo > 0)
        'real_labels': False,       # use real pose / gravity labels in training (plan: self-supervised only -> False)
    },
    'encoder': {
        'name': 'convnext', 'module': None,   # module: import path that registers a custom encoder
        'dims': [40, 80, 160, 320], 'depths': [2, 2, 6, 2],
        'drop_path': 0.0, 'ls_init': 0.1, 'in_ch': 3, 'pretrained': None,
    },
    'model': {
        'dec_dim': 64, 'head_dim': 64,
        'attn_dim': 128, 'attn_heads': 4, 'attn_layers': 2,
        'corr8_dim': 64, 'corr4_dim': 32, 'corr_radius': 4,
        'flow_hid': 64, 'iters8': 2, 'iters4': 1,
        'pose_dim': 128, 'emb_px': 128, 'emb_img': 256,
        'f_canon': 100.0,           # canonical focal (px at 320 width) for metric depth
        'decode_frame2': False,
        'pose_epi': False,          # v2: blend a depth-free epipolar direction (parallax-weighted) into the GN pose
        'pose_v': 3,                # 3: differentiable Gauss-Newton pose from predicted flow + metric depth with learned weights
                                    #    + learned residual; 2: conv head on bearing correspondences; 1: first version (pooled features)
        'fine': False,              # stride-2 refinement branch in the dense decoder (image skip)
    },
    'loss': {
        'weighting': 'learned',     # learned (Kendall) | fixed
        'w': {'depth_rel': 1.0, 'depth_grad': 0.5, 'depth_metric': 1.0, 'normals': 1.0, 'sem': 1.0,
              'inst_center': 1.0, 'inst_offset': 1.0, 'flow': 1.0, 'flow_nll': 1.0, 'status': 1.0,
              'pose_rot': 1.0, 'pose_dir': 1.0, 'pose_scale': 1.0, 'gravity': 1.0, 'sky': 0.5, 'kp': 0.5,
              'nce': 0.5, 'vicreg': 0.1, 'photo': 0.0, 'distill_feat': 0.0, 'distill_out': 0.0,
              'depth_scale': 0.0, 'depth_tc': 0.0},   # v2 scale terms (off by default)
        'flow_scales': [0.1, 0.2, 0.4, 0.7, 1.0],   # weights, coarse -> fine (last = full res)
        'nce_points': 128, 'nce_temp': 0.07, 'nce_radius': 12.0,
        'flow_occ_w': 0.25,         # weight of OUT_OF_FRAME / OCCLUDED pixels in the flow losses (their geometric label is correct)
        'selfsup_flow': True,       # supervise flow on self-supervised (warped) real pairs
        'logvar_clamp': 2.0,
    },
    'distill': {'teacher_ckpt': None, 'feat_levels': [1, 2, 3],
                'outputs': ['flow', 'depth_log', 'normals', 'sem', 'flow_logsig', 'depth_logsig']},
    'aug': {'photometric': True, 'grey_p': 0.3, 'green_p': 0.2, 'noise': 0.02, 'blur_p': 0.2},
    'train': {
        'total_steps': 20000, 'warmup': 500, 'lr': 1.0e-3, 'min_lr': 1.0e-5, 'wd': 0.05,
        'clip': 1.0, 'amp': True, 'amp_dtype': 'fp16', 'ema': 0.999, 'accum': 1,
        'val_every': 1000, 'val_batches': 20, 'heldout_batches': 8, 'log_every': 50, 'ckpt_minutes': 10,
        'panel_n': 4, 'channels_last': True, 'compile': False,
    },
}


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def load_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            merge(cfg, yaml.safe_load(f) or {})
    for ov in overrides:
        k, v = ov.split('=', 1)
        v = yaml.safe_load(v)
        cur = cfg
        ks = k.split('.')
        for p in ks[:-1]:
            cur = cur.setdefault(p, {})
        cur[ks[-1]] = v
    return to_ad(cfg)
