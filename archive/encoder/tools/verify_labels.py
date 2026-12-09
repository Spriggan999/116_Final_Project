"""enc/tools/verify_labels.py (encdata): numerical label checks on shards (decoded through the same codecs the loader uses).
usage: verify_labels.py SHARD_DIR_OR_GLOB [--clips N] [--raw NPZ_DIR]
Checks per clip, frame pair (k, k+1):
  flow_geo   |renderer forward flow - flow from depth_k + T_{k+1,k} + K| on VALID pixels (median / 90 % / 99 %, px)
  status     agreement of the renderer status with the status derived from depth (VALID / OUT_OF_FRAME / OCCLUDED / MISS)
  photo      mean |I_k - warp(I_{k+1}, flow)| on VALID pixels vs the same without warping (grey levels)
  normals    angle between stored normals and normals derived from depth (median, deg) on smooth pixels
  gravity    angle between -gravity and the stored normal on pixels whose normal is within 10 deg of world-up
"""
import sys, glob, argparse, json
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import shardio as S

ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('--clips', type=int, default=40); ap.add_argument('--json', default='')
a = ap.parse_args()
paths = sorted(glob.glob(a.src + '/*.zip')) if Path(a.src).is_dir() else sorted(glob.glob(a.src))
rng = np.random.default_rng(0)
R = {k: [] for k in ['geo_med', 'geo_p90', 'geo_p99', 'geo_med_gap2', 'photo_warp', 'photo_nowarp', 'nrm_med', 'nrm_p90', 'grav_med', 'st_agree', 'occ_iou', 'oof_agree', 'valid_frac', 'flow_mag']}
todo = []
for p in paths:
    sh = S.Shard(p)
    for ci in range(len(sh.clips)):
        todo.append((p, ci))
    sh.close()
pick = [todo[i] for i in rng.choice(len(todo), min(a.clips, len(todo)), replace=False)]
cache = {}
for p, ci in pick:
    sh = cache.setdefault(p, S.Shard(p)); rec = sh.clips[ci]
    Tw = [np.vstack([np.array(t).reshape(3, 4), [0, 0, 0, 1]]) for t in rec['T_w_c']]
    for k in range(rec['n'] - 1):
        K0, K1 = rec['K'][k], rec['K'][k + 1]
        d0, d1 = sh.get(ci, 'depth', k), sh.get(ci, 'depth', k + 1)
        fl, st = sh.get(ci, 'flow', k), sh.get(ci, 'fstat', k)
        T10 = np.linalg.inv(Tw[k + 1]) @ Tw[k]
        gf, gs = S.flow_from_depth(d0, K0, K1, T10, d1)
        v = st == S.FLOW_VALID
        if v.sum() < 100:
            continue
        e = np.linalg.norm(fl - gf, axis=-1)[v]
        R['geo_med'].append(np.median(e)); R['geo_p90'].append(np.percentile(e, 90)); R['geo_p99'].append(np.percentile(e, 99))
        R['flow_mag'].append(np.median(np.linalg.norm(fl, axis=-1)[v])); R['valid_frac'].append(v.mean())
        R['st_agree'].append((st == gs).mean())
        o1, o2 = st == S.FLOW_OCCLUDED, gs == S.FLOW_OCCLUDED
        if (o1 | o2).sum() > 20:
            R['occ_iou'].append((o1 & o2).sum() / (o1 | o2).sum())
        R['oof_agree'].append(((st == S.FLOW_OUT_OF_FRAME) == (gs == S.FLOW_OUT_OF_FRAME)).mean())
        i0 = sh.get(ci, 'rgb', k).astype(np.float32); i1 = sh.get(ci, 'rgb', k + 1).astype(np.float32)
        u, vv = S.pixel_grid(*d0.shape)
        w1 = cv2.remap(i1, u + fl[..., 0], vv + fl[..., 1], cv2.INTER_LINEAR)
        R['photo_warp'].append(np.abs(i0 - w1).mean(-1)[v].mean()); R['photo_nowarp'].append(np.abs(i0 - i1).mean(-1)[v].mean())
        n, nv = sh.get(ci, 'normals', k)
        dn, dv = S.normals_from_depth(d0, K0)
        # smooth pixels only: depth-derived normals are meaningless across depth edges
        lap = np.abs(cv2.Laplacian(np.log(np.maximum(d0, 1e-3)), cv2.CV_32F, ksize=3))
        m = nv & dv & (cv2.dilate((lap > 0.01).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        if m.sum() > 100:
            ang = np.degrees(np.arccos(np.clip((n * dn).sum(-1), -1, 1)))[m]
            R['nrm_med'].append(np.median(ang)); R['nrm_p90'].append(np.percentile(ang, 90))
        g = np.array(rec['gravity'][k], np.float32)
        up = nv & ((n @ -g) > np.cos(np.radians(10)))
        if up.sum() > 200:
            R['grav_med'].append(np.median(np.degrees(np.arccos(np.clip(n[up] @ -g, -1, 1)))))
    if rec['n'] >= 3:   # gap-2 composition check: derived flow 0->2 against renderer flow chained 0->1->2 (nearest lookup)
        d0 = sh.get(ci, 'depth', 0); f01 = sh.get(ci, 'flow', 0); f12 = sh.get(ci, 'flow', 1); s01 = sh.get(ci, 'fstat', 0); s12 = sh.get(ci, 'fstat', 1)
        T20 = np.linalg.inv(Tw[2]) @ Tw[0]
        g02, gs02 = S.flow_from_depth(d0, rec['K'][0], rec['K'][2], T20, sh.get(ci, 'depth', 2))
        u, vv = S.pixel_grid(*d0.shape)
        f12w = cv2.remap(f12, u + f01[..., 0], vv + f01[..., 1], cv2.INTER_LINEAR)
        s12w = cv2.remap(s12, u + f01[..., 0], vv + f01[..., 1], cv2.INTER_NEAREST, borderValue=3)
        ok = (s01 == 0) & (s12w == 0) & (gs02 == 0)
        if ok.sum() > 100:
            R['geo_med_gap2'].append(np.median(np.linalg.norm(f01 + f12w - g02, axis=-1)[ok]))
out = {k: (float(np.mean(v)) if v else None) for k, v in R.items()}
out['pairs'] = len(R['geo_med']); out['clips'] = len(pick); out['src'] = a.src
for k, v in out.items():
    print(f'{k:14s} {v}')
if a.json:
    Path(a.json).write_text(json.dumps(out, indent=1))
