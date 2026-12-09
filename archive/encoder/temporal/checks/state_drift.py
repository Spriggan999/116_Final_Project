"""long-sequence state drift check (CPU): per-frame median corner depth bias (head ln depth vs side_gt) along a dev flight for
v3b (per-frame) and a temporal checkpoint with the state carried over the whole flight vs reset every R frames.
python temporal/checks/state_drift.py CKPT SET FLIGHT [n_frames]"""
import sys, os, json
ENC = '/var/tmp/realism-94445/enc'
sys.path[:0] = [ENC + '/temporal', ENC]
import torch
torch.set_num_threads(16)
import numpy as np
import torch.nn.functional as F
import embed_eval as E
E.DEV = os.environ.get('DEV', 'cpu')
import tdata
from tmodel import TemporalTeacher
from eval import load_model


def run(m, fr, K, Rg, reset, temporal=True, bs=24, norot=False):
    out, h, fp = [], None, None
    n = fr.shape[0]
    for s in range(0, n, bs):
        x = torch.from_numpy(np.ascontiguousarray(fr[s:s + bs])).to(E.DEV).float().div(255)
        x = x.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
        L = x.shape[0]
        img = x.unsqueeze(0); Ks = K.expand(L, 4).unsqueeze(0)
        if reset and s % reset == 0:
            h, fp = None, None
        rot = Rg[s:s + L - 1].unsqueeze(0) if (L > 1 and not norot) else None
        rp = Rg[s - 1].unsqueeze(0) if (s > 0 and h is not None and not norot) else None
        with torch.no_grad():
            fused, hs, h, fp = m.encode_seq(img, Ks, rot, None, h_init=h, rot_prev=rp, f_prev=fp)
            o = m.single(img, Ks, fused, list(range(L)))
        out.append(F.adaptive_avg_pool2d(o['depth_log'].float(), (30, 40))[:, 0].cpu())
    return torch.cat(out).numpy()


def main():
    ck_path = sys.argv[1]
    for pair in sys.argv[2].split(','):
        st, fl = pair.split(':')
        one(ck_path, st, fl, int(sys.argv[3]) if len(sys.argv) > 3 else 1200)


def one(ck_path, st, fl, nf):
    v3b = ENC + '/ckpt/teacher-s-v3b/best.pt'
    m0 = TemporalTeacher(load_model(v3b, device=E.DEV)[0]).to(E.DEV).float().eval()
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    m1 = TemporalTeacher(load_model(v3b, device=E.DEV)[0])
    if ck['args'].get('cov_k'):
        m1.add_cov(ck['args']['cov_k'])
    m1.load_state_dict(ck['ema']); m1 = m1.to(E.DEV).float().eval()
    feed = os.path.join(E.feed_root(st), fl)
    cj = json.load(open(os.path.join(feed, 'config.json')))
    n = min(int(open(os.path.join(feed, 'shape.txt')).read().split()[0]), nf)
    fr = np.memmap(os.path.join(feed, 'frames.g8'), dtype=np.uint8, mode='r')[:n * 240 * 320].reshape(n, 240, 320)
    G = E.load_side(os.path.join(E.SIDE_GT, st, fl + '.bin'))[:n, :, :, 0]
    K = torch.tensor([[cj['fx'], cj['fy'], cj['cx'], cj['cy']]], dtype=torch.float32, device=E.DEV)
    Rg = torch.from_numpy(tdata.Flight(feed, 'x').Rg).float().to(E.DEV)
    V = os.environ.get('VARIANTS', 'v3b,t_carry,t_reset24,t_reset96').split(',')
    fns = {'v3b': lambda: run(m0, fr, K, Rg, 0), 't_carry': lambda: run(m1, fr, K, Rg, 0), 't_reset24': lambda: run(m1, fr, K, Rg, 24),
           't_reset96': lambda: run(m1, fr, K, Rg, 96), 't_reset5': lambda: run(m1, fr, K, Rg, 5, bs=5), 't_norot': lambda: run(m1, fr, K, Rg, 0, norot=True),
           't_single': lambda: run(m1, fr, K, Rg, 1, bs=1), 'v3b_single': lambda: run(m0, fr, K, Rg, 1, bs=1)}
    res = {v: fns[v]() for v in V}
    for nm, P in res.items():
        b = np.array([np.nanmedian((P[k] - G[k])[np.isfinite(G[k])]) if np.isfinite(G[k]).sum() > 20 else np.nan for k in range(n)])
        seg = [np.nanmean(b[i:i + 48]) for i in range(0, n, 48)]
        print(f'{st}/{fl[-12:]} {nm:10s} bias per 48-frame segment: ' + ' '.join(f'{x:+.2f}' for x in seg), flush=True)


if __name__ == '__main__':
    main()
