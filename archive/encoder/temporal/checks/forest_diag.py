"""forest depth-bias diagnosis (CPU): v3b vs a temporal checkpoint on (a) TRAINING feed windows per domain against the feed
triangulation label (v3b flow k->k+4 + GT pose), (b) val clips per domain/source against shard GT. Median ln(pred/label).
python temporal/checks/forest_diag.py CKPT [n_windows]"""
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


def main():
    ck_path = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    v3b = ENC + '/ckpt/teacher-s-v3b/best.pt'
    teacher = load_model(v3b, device='cpu')[0].float().eval()
    base, cfg, _ = load_model(v3b, device='cpu')
    m0 = TemporalTeacher(base).float().eval()
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    m1 = TemporalTeacher(load_model(v3b, device='cpu')[0])
    if ck['args'].get('cov_k'):
        m1.add_cov(ck['args']['cov_k'])
    m1.load_state_dict(ck['ema']); m1 = m1.float().eval()
    models = {'v3b': m0, 't': m1}
    if os.environ.get('NOFUSE'):          # t1 base weights with the state fusion adapters zeroed, and v3b + t1 decoder only
        m2 = TemporalTeacher(load_model(v3b, device='cpu')[0])
        if ck['args'].get('cov_k'):
            m2.add_cov(ck['args']['cov_k'])
        m2.load_state_dict(ck['ema'])
        for a in (m2.a8, m2.a16, m2.a32):
            torch.nn.init.zeros_(a.weight); torch.nn.init.zeros_(a.bias)
        models['t_nofuse'] = m2.float().eval()
    fl = tdata.train_flights()
    out = {}
    with torch.no_grad():
        for dom in ([] if os.environ.get('CLIP_ONLY') else ('room', 'warehouse', 'forest', 'real')):
            fs = [f for f in fl if f.domain == dom]
            ds = tdata.FeedDataset(fs, L=10, aug=False, seed=5)
            for i in range(nw):
                w = ds[i]
                img = w['img'].float().unsqueeze(0)
                if img.max() > 2: img = img / 255
                K = w['K'].float().unsqueeze(0); P = w['pose'].float().unsqueeze(0)
                ks = [0, 2, 4]
                i1 = torch.cat([img[:, k] for k in ks]); i4 = torch.cat([img[:, k + 4] for k in ks]); Kp = torch.cat([K[:, k] for k in ks])
                to = teacher(i1, i4, Kp, decode_frame2=False)
                P1 = torch.cat([P[:, k] for k in ks]); P4 = torch.cat([P[:, k + 4] for k in ks])
                R = P1[:, :3, :3].transpose(1, 2) @ P4[:, :3, :3]
                t = torch.einsum('bji,bj->bi', P1[:, :3, :3], P4[:, :3, 3] - P1[:, :3, 3])
                z, par = ttrain.triangulate(to['flow'].float(), Kp, R, t)
                pv = torch.softmax(to['status'].float(), 1)[:, 0:1]
                fs_ = torch.exp(to['flow_logsig'].float())
                wgt = (par / 3.0).clamp(max=1.0) * (pv > 0.7).float() * (fs_ < 0.6).float() * (par > 1.0).float() * (z > 0).float()
                lz = torch.log(z.clamp(min=0.1)); msk = wgt > 0.3
                gy = w['gyro'].float().unsqueeze(0)
                for nm, m in models.items():
                    fused, hs, _, _ = m.encode_seq(img, K, gy, torch.ones(1, dtype=torch.bool))
                    o = m.single(img, K, fused, ks)
                    e = (o['depth_log'].float() - lz)[msk]
                    if e.numel() > 50:
                        out.setdefault(f'feed/{dom}/{nm}', []).append(float(e.median()))
                print(dom, i, {k: round(v[-1], 3) for k, v in out.items() if k.startswith(f'feed/{dom}')}, flush=True)
        vl = tdata.clip_loader(cfg.data.index, 'val', 8, 2, seed=123, aug='none', crop_scale=(1.0, 1.0), grey_p=0.0, mblur_p=0.0)
        for bi, c in enumerate(vl):
            if bi >= nw:
                break
            img = c['img'].float()
            if img.max() > 2: img = img / 255
            B, T = img.shape[:2]
            pb = ttrain.clip_pair_batch(c, [0], cfg)
            vm = (pb['depth'] > 0) & pb['avail']['metric'].view(-1, 1, 1, 1)
            for nm, m in models.items():
                Pc = ttrain.chain_poses(c['T_k1_k'])
                rot = Pc[:, :-1, :3, :3].transpose(-1, -2) @ Pc[:, 1:, :3, :3]
                fused, hs, _, _ = m.encode_seq(c['img'].float(), c['K'].float(), rot, c['avail'][:, 6].bool())
                o = m.single(c['img'].float(), c['K'].float(), fused, [0])
                for b in range(B):
                    if vm[b].sum() < 50:
                        continue
                    e = (o['depth_log'][b].float() - torch.log(pb['depth'][b].clamp(min=1e-3)))[vm[b]]
                    key = f"clip/{tdata.D.DOMAINS[int(c['domain'][b])]}/{c['source'][b]}/{nm}"
                    out.setdefault(key, []).append(float(e.median()))
            print('clip batch', bi, flush=True)
    summ = {k: [round(float(np.mean(v)), 3), len(v)] for k, v in sorted(out.items())}
    print(json.dumps(summ, indent=0))


if __name__ == '__main__':
    main()
