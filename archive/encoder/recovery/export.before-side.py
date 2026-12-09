"""Dump predictions for a feed folder (for the downstream VIO test). Owner: encteacher.

    python export.py --ckpt ckpt/teacher-s-v1/best.pt --feed <feed folder> --out <out dir> [--gap 1] [--max-frames N] [--half]

Feed folder = real2-style: config.json (width, height, fx, fy, cx, cy), frames.g8 (N x H x W uint8, one channel;
replicated to 3 channels) or frames.rgb8 (N x H x W x 3). For every frame k >= gap the pair (k-gap -> k) is run.
Output (numpy, memory-mappable; index i = frame k = i + gap):
    flow.f16        [M,2,H,W] float16  flow from frame k-gap to frame k on the k-gap pixel grid, pixels
    flow_sigma.f16  [M,H,W]   float16  predicted flow sigma (px)
    valid.u8        [M,H,W]   uint8    P(status = VALID) * 255
    depth.f16       [M,H,W]   float16  metric depth of frame k-gap (metres)
    depth_sigma.f16 [M,H,W]   float16  sigma of log depth
    pose.f32        [M,10]    rotvec(3) of T_c(k-gap)_c(k), unit translation direction(3), log|t|, log-sigmas(3)
    meta.json       shapes, gap, checkpoint, conventions
--half stores every output at half resolution (flow values stay in full-resolution pixels).
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib  # noqa: F401  (safe numpy first)
import numpy as np
import torch
import torch.nn.functional as F
from eval import load_model, amp_ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--feed', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--gap', type=int, default=1)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--half', action='store_true')
    a = ap.parse_args()
    model, cfg, ck = load_model(a.ckpt)
    cj = json.load(open(os.path.join(a.feed, 'config.json')))
    H, W = cj['height'], cj['width']
    if os.path.exists(os.path.join(a.feed, 'frames.rgb8')):
        fr = np.memmap(os.path.join(a.feed, 'frames.rgb8'), dtype=np.uint8, mode='r')
        fr = fr[:fr.size // (H * W * 3) * H * W * 3].reshape(-1, H, W, 3)
    else:
        fr = np.memmap(os.path.join(a.feed, 'frames.g8'), dtype=np.uint8, mode='r')
        fr = fr[:fr.size // (H * W) * H * W].reshape(-1, H, W)
    n = fr.shape[0] if not a.max_frames else min(fr.shape[0], a.max_frames)
    M = n - a.gap
    os.makedirs(a.out, exist_ok=True)
    h, w = (H // 2, W // 2) if a.half else (H, W)
    mm = lambda name, dt, shape: np.lib.format.open_memmap(os.path.join(a.out, name + '.npy'), mode='w+', dtype=dt, shape=shape)
    o_flow, o_sig = mm('flow', np.float16, (M, 2, h, w)), mm('flow_sigma', np.float16, (M, h, w))
    o_val, o_dep, o_ds = mm('valid', np.uint8, (M, h, w)), mm('depth', np.float16, (M, h, w)), mm('depth_sigma', np.float16, (M, h, w))
    o_pose = mm('pose', np.float32, (M, 10))
    K = torch.tensor([cj['fx'], cj['fy'], cj['cx'], cj['cy']], device='cuda', dtype=torch.float32).unsqueeze(0)

    def img(ii):
        x = torch.from_numpy(np.stack([fr[i] for i in ii])).cuda().float() / 255
        return x.unsqueeze(1).expand(-1, 3, -1, -1) if x.dim() == 3 else x.permute(0, 3, 1, 2)

    rs = (lambda x: F.avg_pool2d(x, 2)) if a.half else (lambda x: x)
    with torch.no_grad():
        for s in range(0, M, a.bs):
            ii = list(range(s, min(s + a.bs, M)))
            with amp_ctx(cfg):
                out = model(img(ii), img([i + a.gap for i in ii]), K.expand(len(ii), 4))
            sl = slice(s, s + len(ii))
            o_flow[sl] = rs(out['flow'].float()).cpu().numpy()
            o_sig[sl] = rs(torch.exp(out['flow_logsig'].float()))[:, 0].cpu().numpy()
            o_val[sl] = (rs(torch.softmax(out['status'].float(), 1)[:, 0:1])[:, 0] * 255).round().byte().cpu().numpy()
            o_dep[sl] = rs(torch.exp(out['depth_log'].float()))[:, 0].clamp(max=6e4).cpu().numpy()
            o_ds[sl] = rs(torch.exp(out['depth_logsig'].float()))[:, 0].cpu().numpy()
            o_pose[sl] = torch.cat([out['pose_rot'], out['pose_dir'], out['pose_logscale'].unsqueeze(1), out['pose_logsig']], 1).float().cpu().numpy()
    for o in (o_flow, o_sig, o_val, o_dep, o_ds, o_pose):
        o.flush()
    json.dump({'feed': a.feed, 'ckpt': a.ckpt, 'step': ck.get('step'), 'gap': a.gap, 'n_pairs': M, 'size': [h, w], 'half': a.half,
               'conventions': 'index i = pair (frame i -> frame i+gap); flow in full-res pixels on the frame-i grid; '
                              'depth = metric depth of frame i; pose = T_c(i)_c(i+gap) rotvec, unit t, log|t|, log-sigmas(rot,dir,scale)'},
              open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print('wrote', a.out, 'pairs', M)


if __name__ == '__main__':
    main()
