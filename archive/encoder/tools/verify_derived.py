"""enc/tools/verify_derived.py (encdata): label checks for sources WITHOUT renderer flow (public datasets: flow = rigid flow from
depth + pose). usage: verify_derived.py SHARD_DIR_OR_GLOB [--clips N] [--json OUT] [--gaps 1,2,4]
Per sampled clip and frame gap g (frames 0 -> g):
  photo      mean |I_0 - warp(I_g, flow)| on VALID pixels vs no warp (grey levels)
  dis        |derived flow - DIS optical flow (OpenCV, image-only)| median on VALID pixels (px): independent flow check
  zcons      |z predicted in frame g - depth_g at the target pixel| / z, median over in-frame pixels (checks pose + depth + K + time base)
  normals    stored normals vs depth-derived normals on smooth pixels (deg);  gravity: angle of -gravity to normals near world-up
"""
import sys, glob, argparse, json
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import shardio as S

ap = argparse.ArgumentParser(); ap.add_argument('src'); ap.add_argument('--clips', type=int, default=40); ap.add_argument('--json', default='')
ap.add_argument('--gaps', default='1,2,4'); ap.add_argument('--scene', default='')
a = ap.parse_args()
paths = sorted(glob.glob(a.src + '/*.zip')) if Path(a.src).is_dir() else sorted(glob.glob(a.src))
rng = np.random.default_rng(0)
todo = []
for p in paths:
    sh = S.Shard(p)
    todo += [(p, ci) for ci in range(len(sh.clips)) if a.scene in sh.clips[ci]['scene']]
    sh.close()
pick = [todo[i] for i in rng.choice(len(todo), min(a.clips, len(todo)), replace=False)]
gaps = [int(g) for g in a.gaps.split(',')]
R = {}
add = lambda k, v: R.setdefault(k, []).append(float(v))
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
cache = {}
for p, ci in pick:
    sh = cache.setdefault(p, S.Shard(p)); rec = sh.clips[ci]
    Tw = [np.vstack([np.array(t).reshape(3, 4), [0, 0, 0, 1]]) for t in rec['T_w_c']]
    d0 = sh.get(ci, 'depth', 0); K0 = rec['K'][0]; h, w = d0.shape
    u, v = S.pixel_grid(h, w)
    i0 = sh.get(ci, 'rgb', 0); g0 = cv2.cvtColor(i0, cv2.COLOR_RGB2GRAY)
    for g in gaps:
        if g >= rec['n']:
            continue
        K1 = rec['K'][g]; d1 = sh.get(ci, 'depth', g); T = np.linalg.inv(Tw[g]) @ Tw[0]
        fl, st = S.flow_from_depth(d0, K0, K1, T, d1)
        ok = st == S.FLOW_VALID
        if ok.sum() < 500:
            continue
        i1 = sh.get(ci, 'rgb', g); g1 = cv2.cvtColor(i1, cv2.COLOR_RGB2GRAY)
        w1 = cv2.remap(i1.astype(np.float32), u + fl[..., 0], v + fl[..., 1], cv2.INTER_LINEAR)
        add(f'photo_warp_g{g}', np.abs(i0.astype(np.float32) - w1).mean(-1)[ok].mean()); add(f'photo_nowarp_g{g}', np.abs(i0.astype(np.float32) - i1).mean(-1)[ok].mean())
        of = dis.calc(g0, g1, None)
        e = np.linalg.norm(of - fl, axis=-1)[ok]
        add(f'dis_med_g{g}', np.median(e)); add(f'flow_med_g{g}', np.median(np.linalg.norm(fl, axis=-1)[ok])); add(f'valid_g{g}', ok.mean())
        add(f'occ_g{g}', (st == S.FLOW_OCCLUDED).mean()); add(f'oof_g{g}', (st == S.FLOW_OUT_OF_FRAME).mean())
        # depth consistency
        x, y = (u - K0[2]) / K0[0], (v - K0[3]) / K0[1]
        P = np.stack([x * d0, y * d0, d0], -1) @ T[:3, :3].T.astype(np.float32) + T[:3, 3].astype(np.float32)
        u1 = np.rint(P[..., 0] / np.maximum(P[..., 2], 1e-6) * K1[0] + K1[2]).astype(int); v1 = np.rint(P[..., 1] / np.maximum(P[..., 2], 1e-6) * K1[1] + K1[3]).astype(int)
        m = (d0 > 0) & (P[..., 2] > 0) & (u1 >= 0) & (u1 < w) & (v1 >= 0) & (v1 < h)
        z1 = d1[np.clip(v1, 0, h - 1), np.clip(u1, 0, w - 1)]; m &= z1 > 0
        if m.sum() > 500:
            r = np.abs(P[..., 2] - z1)[m] / P[..., 2][m]
            add(f'zcons_med_g{g}', np.median(r)); add(f'zcons_in3pct_g{g}', (r < 0.03).mean())
    if rec['avail'].get('normals'):
        n, nv = sh.get(ci, 'normals', 0)
        dn, dv = S.normals_from_depth(d0, K0)
        lap = np.abs(cv2.Laplacian(np.log(np.maximum(d0, 1e-3)), cv2.CV_32F, ksize=3))
        m = nv & dv & (d0 > 0) & (cv2.dilate((lap > 0.01).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        if m.sum() > 100:
            ang = np.degrees(np.arccos(np.clip((n * dn).sum(-1), -1, 1)))[m]
            add('nrm_med', np.median(ang)); add('nrm_p90', np.percentile(ang, 90))
        if rec['avail'].get('gravity'):
            gv = np.array(rec['gravity'][0], np.float32)
            up = nv & ((n @ -gv) > np.cos(np.radians(10)))
            if up.sum() > 200:
                add('grav_med', np.median(np.degrees(np.arccos(np.clip(n[up] @ -gv, -1, 1)))))
            add('up_frac', (nv & ((n @ -gv) > 0.5)).mean())
out = {k: float(np.mean(v)) for k, v in sorted(R.items())}
out['clips'] = len(pick); out['src'] = a.src
for k, v in out.items():
    print(f'{k:18s} {v if isinstance(v, (str, int)) else round(v, 4)}')
if a.json:
    Path(a.json).write_text(json.dumps(out, indent=1))
