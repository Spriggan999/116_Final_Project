"""Dump teacher predictions for feed folders (for the downstream VIO test). Owner: encteacher.

Two modes.

1) SIDE FILES for the downstream harness (student/vins_enc/host_run_enc.cpp), whole feed sets at once:
    python export.py --ckpt ckpt/teacher-s-v1/best.pt --side-out ckpt/teacher-s-v1/side_<step> \
                     --sets yaw-dev r3-v7f-dev r3-v8f-dev real2-dev [--grid 30x40] [--bs 32]
   Feed set = folder of feed folders under /tmp/learned-<uid>/feeds (or an absolute path); feed folder = config.json
   (fx, fy, cx, cy), shape.txt (first 3 numbers: N H W), frames.g8 (N x H x W uint8, ONE grey/green channel -> replicated
   to R = G = B) or frames.rgb8.  Dev splits only (set names must end in -dev).
   Per flight it writes <side-out>/<set>/<flight>.bin, format 'ENC1':
       int32 magic 0x31434E45, frames N, gh, gw, nch=6; then float16 [N][gh][gw][6], NaN = no value, channels:
       0 ln z-depth of frame k (m)    1 ln sigma of ln depth (Laplace scale)
       2,3 flow u, v in px from frame k to frame k+1 (on the frame-k grid; full-resolution pixels)
       4 ln flow sigma (px; Laplace: E|err| = 2 sigma)   5 P(flow status = VALID)
     values are cell means (adaptive average pool) of the full-resolution outputs. Pair (k, k+1) lives on frame k, so
     the last frame has no flow (NaN); its depth comes from the reversed pair (N-1, N-2).
   and <flight>.pose.f32 = float32 [N][10]: pose of pair (k, k+1) on frame k: rotvec of T_ck_ck+1 (3; X_ck = R X_ck+1 + t),
     unit translation direction t/|t| (3), ln|t| in m (1), ln sigmas (rot rad, direction chord, ln scale) (3); last row NaN.
   plus <side-out>/<set>/meta.json and <side-out>/export_meta.json (checkpoint, step, conventions).

2) DENSE NPY for one feed (debugging):
    python export.py --ckpt ... --feed <feed folder> --out <dir> [--gap 1] [--max-frames N] [--half]
   flow.npy [M,2,H,W] f16 (frame i -> i+gap, px), flow_sigma.npy, valid.npy (u8, P(valid) x 255), depth.npy (metric, m, frame i),
   depth_sigma.npy (sigma of ln depth), pose.npy [M,10] as above, meta.json.
"""
import argparse, json, os, re, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: F401  (safe numpy first)
import numpy as np
import torch
import torch.nn.functional as F
from eval import load_model, amp_ctx

FEEDS = f'/tmp/learned-{os.getuid()}/feeds'
MAGIC = 0x31434E45


def read_frames(feed):
    cj = json.load(open(os.path.join(feed, 'config.json')))
    H, W = cj['height'], cj['width']
    if os.path.exists(os.path.join(feed, 'frames.rgb8')):
        fr = np.memmap(os.path.join(feed, 'frames.rgb8'), dtype=np.uint8, mode='r')
        fr = fr[:fr.size // (H * W * 3) * H * W * 3].reshape(-1, H, W, 3)
    else:
        fr = np.memmap(os.path.join(feed, 'frames.g8'), dtype=np.uint8, mode='r')
        fr = fr[:fr.size // (H * W) * H * W].reshape(-1, H, W)
    sp = os.path.join(feed, 'shape.txt')
    if os.path.exists(sp):
        n = int(open(sp).read().split()[0])
        assert n <= fr.shape[0], f'{feed}: shape.txt says {n} frames, file holds {fr.shape[0]}'
        fr = fr[:n]
    return fr, cj


def to_img(fr, ii, dev='cuda'):
    x = torch.from_numpy(np.stack([fr[i] for i in ii])).to(dev).float() / 255
    return x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous() if x.dim() == 3 else x.permute(0, 3, 1, 2).contiguous()


def pose_vec(out):
    return torch.cat([out['pose_rot'], out['pose_dir'], out['pose_logscale'].unsqueeze(1), out['pose_logsig']], 1).float()


@torch.no_grad()
def side_feed(model, cfg, feed, out_bin, gh, gw, bs):
    fr, cj = read_frames(feed)
    n = fr.shape[0]
    K = torch.tensor([cj['fx'], cj['fy'], cj['cx'], cj['cy']], device='cuda', dtype=torch.float32).unsqueeze(0)
    side = np.full((n, gh, gw, 6), np.nan, np.float32)
    pose = np.full((n, 10), np.nan, np.float32)
    pool = lambda x: F.adaptive_avg_pool2d(x.float(), (gh, gw))
    for s in range(0, n - 1, bs):
        ii = list(range(s, min(s + bs, n - 1)))
        with amp_ctx(cfg):
            out = model(to_img(fr, ii), to_img(fr, [i + 1 for i in ii]), K.expand(len(ii), 4))
        pv = torch.softmax(out['status'].float(), 1)[:, 0:1]
        full = torch.cat([out['depth_log'].float(), out['depth_logsig'].float(), out['flow'].float(),
                          out['flow_logsig'].float(), pv], 1)
        side[ii[0]:ii[-1] + 1] = pool(full).permute(0, 2, 3, 1).cpu().numpy()
        pose[ii[0]:ii[-1] + 1] = pose_vec(out).cpu().numpy()
    # last frame: depth from the reversed pair (N-1 -> N-2); flow / pose stay NaN
    with amp_ctx(cfg):
        out = model(to_img(fr, [n - 1]), to_img(fr, [n - 2]), K)
    side[n - 1, :, :, 0:2] = pool(torch.cat([out['depth_log'], out['depth_logsig']], 1)).permute(0, 2, 3, 1).cpu().numpy()[0]
    assert np.isfinite(side[:n - 1]).all() and np.isfinite(side[n - 1, :, :, :2]).all(), f'non-finite output in {feed}'
    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    tmp = out_bin + '.tmp'
    with open(tmp, 'wb') as f:
        np.array([MAGIC, n, gh, gw, 6], np.int32).tofile(f)
        side.astype(np.float16).tofile(f)
    os.replace(tmp, out_bin)
    pose.tofile(out_bin[:-4] + '.pose.f32')
    return {'frames': n, 'depth_median_m': float(np.exp(np.median(side[:, :, :, 0]))),
            'flow_mag_mean_px': float(np.hypot(side[:n - 1, :, :, 2], side[:n - 1, :, :, 3]).mean()),
            'p_valid_mean': float(side[:n - 1, :, :, 5].mean()),
            'translation_mean_m': float(np.exp(pose[:n - 1, 6]).mean())}


def main_side(a):
    model, cfg, ck = load_model(a.ckpt)
    gh, gw = [int(v) for v in a.grid.split('x')]
    os.makedirs(a.side_out, exist_ok=True)
    em = {'ckpt': os.path.abspath(a.ckpt), 'step': ck.get('step'), 'name': cfg.name, 'grid': [gh, gw], 'channels':
          ['ln_depth_m', 'ln_depth_sigma', 'flow_u_px_k_to_k1', 'flow_v_px_k_to_k1', 'ln_flow_sigma_px', 'p_valid'],
          'pose_f32': 'rotvec T_ck_ck1 (3), unit t (3), ln|t| m (1), ln sigmas rot/dir/scale (3); X_ck = R X_ck1 + t',
          'input': 'grey frames replicated to R=G=B (frames.g8) or RGB (frames.rgb8)', 'sets': {}}
    for s in a.sets:
        root = s if os.path.isabs(s) else os.path.join(FEEDS, s)
        name = os.path.basename(os.path.normpath(root))
        assert re.search(r'-dev\d*$', name), f'dev splits only: {name}'
        t0 = time.time()
        per = {}
        for d in sorted(os.listdir(root)):
            p = os.path.join(root, d)
            if os.path.exists(os.path.join(p, 'frames.g8')) or os.path.exists(os.path.join(p, 'frames.rgb8')):
                per[d] = side_feed(model, cfg, p, os.path.join(a.side_out, name, d + '.bin'), gh, gw, a.bs)
        json.dump({'feed_root': os.path.realpath(root), 'flights': per}, open(os.path.join(a.side_out, name, 'meta.json'), 'w'), indent=1)
        em['sets'][name] = len(per)
        print(f'[export] {name}: {len(per)} flights, {time.time() - t0:.0f} s', flush=True)
    json.dump(em, open(os.path.join(a.side_out, 'export_meta.json'), 'w'), indent=1)
    print('wrote', a.side_out, flush=True)


@torch.no_grad()
def main_dense(a):
    model, cfg, ck = load_model(a.ckpt)
    fr, cj = read_frames(a.feed)
    H, W = cj['height'], cj['width']
    n = fr.shape[0] if not a.max_frames else min(fr.shape[0], a.max_frames)
    M = n - a.gap
    os.makedirs(a.out, exist_ok=True)
    h, w = (H // 2, W // 2) if a.half else (H, W)
    mm = lambda name, dt, shape: np.lib.format.open_memmap(os.path.join(a.out, name + '.npy'), mode='w+', dtype=dt, shape=shape)
    o_flow, o_sig = mm('flow', np.float16, (M, 2, h, w)), mm('flow_sigma', np.float16, (M, h, w))
    o_val, o_dep, o_ds = mm('valid', np.uint8, (M, h, w)), mm('depth', np.float16, (M, h, w)), mm('depth_sigma', np.float16, (M, h, w))
    o_pose = mm('pose', np.float32, (M, 10))
    K = torch.tensor([cj['fx'], cj['fy'], cj['cx'], cj['cy']], device='cuda', dtype=torch.float32).unsqueeze(0)
    rs = (lambda x: F.avg_pool2d(x, 2)) if a.half else (lambda x: x)
    for s in range(0, M, a.bs):
        ii = list(range(s, min(s + a.bs, M)))
        with amp_ctx(cfg):
            out = model(to_img(fr, ii), to_img(fr, [i + a.gap for i in ii]), K.expand(len(ii), 4))
        sl = slice(s, s + len(ii))
        o_flow[sl] = rs(out['flow'].float()).cpu().numpy()
        o_sig[sl] = rs(torch.exp(out['flow_logsig'].float()))[:, 0].cpu().numpy()
        o_val[sl] = (rs(torch.softmax(out['status'].float(), 1)[:, 0:1])[:, 0] * 255).round().byte().cpu().numpy()
        o_dep[sl] = rs(torch.exp(out['depth_log'].float()))[:, 0].clamp(max=6e4).cpu().numpy()
        o_ds[sl] = rs(torch.exp(out['depth_logsig'].float()))[:, 0].cpu().numpy()
        o_pose[sl] = pose_vec(out).cpu().numpy()
    for o in (o_flow, o_sig, o_val, o_dep, o_ds, o_pose):
        o.flush()
    json.dump({'feed': a.feed, 'ckpt': a.ckpt, 'step': ck.get('step'), 'gap': a.gap, 'n_pairs': M, 'size': [h, w], 'half': a.half,
               'conventions': 'index i = pair (frame i -> frame i+gap); flow in full-res pixels on the frame-i grid; '
                              'depth = metric depth of frame i; pose = T_c(i)_c(i+gap) rotvec, unit t, log|t|, log-sigmas(rot,dir,scale)'},
              open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print('wrote', a.out, 'pairs', M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--side-out', default='')
    ap.add_argument('--sets', nargs='+', default=['yaw-dev', 'r3-v7f-dev', 'r3-v8f-dev', 'real2-dev'])
    ap.add_argument('--grid', default='30x40')
    ap.add_argument('--feed', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--gap', type=int, default=1)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--half', action='store_true')
    a = ap.parse_args()
    if a.side_out:
        main_side(a)
    else:
        assert a.feed and a.out, '--feed and --out (dense mode) or --side-out (side files)'
        main_dense(a)


if __name__ == '__main__':
    main()
