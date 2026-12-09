#!/usr/bin/env python3
"""Offline fusion analysis on dumped member trajectories (est/<member>/<set>__<flight>.npy, n x 8).
Library: load(members, sets) -> flights; evaluate(fuse_fn, flights) -> per-flight ATE; report(...)."""
import numpy as np
from pathlib import Path
R = Path('/var/tmp/realism-94445/router'); E = R / 'est'; F = Path('/tmp/learned-94445/feeds')
DEV = ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 'agile-hard-dev', 'agile-xfast-dev', 'normal-dev']


def sets_of(names):
    out = []
    for s in names:
        if s == 'rd': out += sorted(p.name for p in F.iterdir() if p.name.startswith('rd-'))
        elif s == 'dev': out += DEV
        else: out.append(s)
    return out


def group(s):
    if s.startswith('rd-'): return 'rd-' + s.split('-')[1].replace('forestig', 'forest')
    if s in ('agile-hard-dev', 'agile-xfast-dev', 'normal-dev'): return 'st2'
    return s


class Flight:
    pass


def load(members, sets=('dev', 'rd')):
    fl = []
    for s in sets_of(sets):
        for d in sorted((F / s).iterdir()):
            if not (d / 'gt.f64').exists(): continue
            fs = [E / m / f'{s}__{d.name}.npy' for m in members]
            if not all(p.exists() for p in fs): continue
            z = np.stack([np.load(p) for p in fs], 1).astype(np.float64)   # n K 8
            f = Flight(); f.set = s; f.name = d.name; f.grp = group(s)
            f.X = z[:, :, :3]; f.S = z[:, :, 3:]
            f.gt = np.fromfile(d / 'gt.f64').reshape(z.shape[0], -1)[:, :3]
            fl.append(f)
    return fl


def ate(e, g):
    e = np.where(np.isfinite(e), e, 0)
    return np.sqrt(((e - g) ** 2).sum(1).mean())


def wmean(X, W):
    """X n K 3, W n K (nonneg) -> n 3; members with nan positions get weight 0"""
    ok = np.isfinite(X).all(2)
    W = np.where(ok, W, 0); Xz = np.where(ok[:, :, None], X, 0)
    ws = W.sum(1, keepdims=True); ws[ws == 0] = 1
    return (W[:, :, None] * Xz).sum(1) / ws


def evaluate(fuse, fl, idx=None):
    out = []
    for f in fl:
        X = f.X if idx is None else f.X[:, idx]; S = f.S if idx is None else f.S[:, idx]
        out.append(ate(fuse(X, S), f.gt))
    return np.array(out)


def mean_fuse(X, S):
    return wmean(X, np.ones(X.shape[:2]))


GORDER = ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 'st2', 'rd-room', 'rd-warehouse', 'rd-forest']


def score(v, fl):
    g = np.array([f.grp for f in fl]); r = {k: v[g == k].mean() for k in GORDER if (g == k).any()}
    sl = 0.5 * r.get('s3-dev', 0) + 0.25 * r.get('s3-warehouse-dev', 0) + 0.25 * r.get('s3-forest-dev', 0)
    rdw = 0.5 * r.get('rd-room', 0) + 0.25 * r.get('rd-warehouse', 0) + 0.25 * r.get('rd-forest', 0)
    return r, sl, rdw


def row(name, v, fl, ref=None):
    r, sl, rdw = score(v, fl)
    s = f'{name[:26]:26s}' + ''.join(f'{r.get(k, np.nan):8.3f}' for k in GORDER) + f'  SL {sl:.3f} RDW {rdw:.3f} ALL {v.mean():.3f}'
    if ref is not None:
        d = v - ref; s += f'  d {d.mean():+.3f} se {d.std(ddof=1)/np.sqrt(len(d)):.3f} b {int((d<0).sum())}/{len(d)}'
        _, sl0, rd0 = score(ref, fl); s += f' dSL {100*(sl/sl0-1):+.1f}% dRDW {100*(rdw/rd0-1):+.1f}%'
    return s


def header():
    return f'{"model":26s}' + ''.join(f'{k[:7]:>8s}' for k in GORDER)
