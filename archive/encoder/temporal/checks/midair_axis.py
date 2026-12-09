"""MidAir depth convention check (CPU): median ln(pred/GT) vs off-axis angle on MidAir val clips (frame 0), v3b and a temporal
checkpoint. A range-vs-z mix-up would give a cos-shaped trend: ln(1/cos(a)) = +0.02 at 12 deg, +0.07 at 21, +0.16 at 30, +0.29 at 41.
Also compares other forest sources as a control. python temporal/checks/midair_axis.py CKPT [n_batches]"""
import sys, os, json
ENC = '/var/tmp/realism-94445/enc'
sys.path[:0] = [ENC + '/temporal', ENC]
import torch
torch.set_num_threads(10)
import numpy as np
import ttrain
ttrain.DEV = 'cpu'
import tdata
from tmodel import TemporalTeacher
from eval import load_model
from lib.model import ray_map

BINS = [0, 10, 20, 30, 40, 50, 70]


def main():
    ck_path = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    v3b = ENC + '/ckpt/teacher-s-v3b/best.pt'
    base, cfg, _ = load_model(v3b, device='cpu')
    m0 = TemporalTeacher(base).float().eval()
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    m1 = TemporalTeacher(load_model(v3b, device='cpu')[0])
    if ck['args'].get('cov_k'):
        m1.add_cov(ck['args']['cov_k'])
    m1.load_state_dict(ck['ema']); m1 = m1.float().eval()
    acc = {}
    vl = tdata.clip_loader(cfg.data.index, 'val', 8, 2, seed=7, aug='none', crop_scale=(1.0, 1.0), grey_p=0.0, mblur_p=0.0, domains=('forest',))
    with torch.no_grad():
        for bi, c in enumerate(vl):
            if bi >= nb:
                break
            B, T = c['img'].shape[:2]
            H, W = c['img'].shape[-2:]
            pb = ttrain.clip_pair_batch(c, [0], cfg)
            vm = (pb['depth'] > 0) & pb['avail']['metric'].view(-1, 1, 1, 1)
            K = c['K'][:, 0].float()
            ray = ray_map(K, H, W, H, W)
            ang = torch.rad2deg(torch.acos(ray[:, 2:3] / ray.norm(dim=1, keepdim=True)))
            Pc = ttrain.chain_poses(c['T_k1_k'])
            rot = Pc[:, :-1, :3, :3].transpose(-1, -2) @ Pc[:, 1:, :3, :3]
            for nm, m in (('v3b', m0), ('t', m1)):
                fused, hs, _, _ = m.encode_seq(c['img'].float(), c['K'].float(), rot, c['avail'][:, 6].bool())
                o = m.single(c['img'].float(), c['K'].float(), fused, [0])
                e = o['depth_log'].float() - torch.log(pb['depth'].clamp(min=1e-3))
                for b in range(B):
                    src = 'midair' if 'midair' in str(c['source'][b]) or int(c['source'][b]) == 1 else 'other'
                    eb = e[b][vm[b]]
                    if eb.numel() < 200:
                        continue
                    med = eb.median()
                    for lo, hi in zip(BINS[:-1], BINS[1:]):
                        mm = vm[b] & (ang[b] >= lo) & (ang[b] < hi)
                        if mm.sum() > 30:
                            acc.setdefault((src, nm, f'{lo}-{hi}'), []).append(float((e[b][mm] - med).median()))
                    acc.setdefault((src, nm, 'abs'), []).append(float(med))
            print('batch', bi, flush=True)
    for k in sorted(acc):
        print(k, round(float(np.mean(acc[k])), 3), len(acc[k]))


if __name__ == '__main__':
    main()
