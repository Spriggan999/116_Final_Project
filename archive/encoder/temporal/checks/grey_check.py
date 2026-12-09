"""does the temporal checkpoint shift depth on GREY input (feeds are grey)? val clips per domain, RGB vs grey-replicated input,
v3b vs CKPT: mean per-image median ln(pred/GT) at (a) all valid pixels (b) top-10% Shi-Tomasi corners.  python ... CKPT [n_batches]"""
import sys, os
ENC = '/var/tmp/realism-94445/enc'
sys.path[:0] = [ENC + '/temporal', ENC]
import torch, numpy as np
import ttrain, tdata
from tmodel import TemporalTeacher
from eval import load_model
DEV = 'cuda'


def main():
    ck_path = sys.argv[1]; nb = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    v3b = ENC + '/ckpt/teacher-s-v3b/best.pt'
    base, cfg, _ = load_model(v3b)
    m0 = TemporalTeacher(base).to(DEV).eval()
    ck = torch.load(ck_path, map_location='cpu', weights_only=True)
    m1 = TemporalTeacher(load_model(v3b)[0])
    if ck['args'].get('cov_k'):
        m1.add_cov(ck['args']['cov_k'])
    m1.load_state_dict(ck['ema']); m1 = m1.to(DEV).eval()
    vl = tdata.clip_loader(cfg.data.index, 'val', 8, 2, seed=123, aug='none', crop_scale=(1.0, 1.0), grey_p=0.0, mblur_p=0.0)
    acc = {}
    with torch.no_grad():
        for bi, c in enumerate(vl):
            if bi >= nb:
                break
            c = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in c.items()}
            img = c['img'].float()
            B, T = img.shape[:2]
            pb = ttrain.clip_pair_batch(c, [0], cfg)
            vm = (pb['depth'] > 0) & (pb['depth'] < 80) & pb['avail']['metric'].view(-1, 1, 1, 1)
            Pc = ttrain.chain_poses(c['T_k1_k'])
            rot = Pc[:, :-1, :3, :3].transpose(-1, -2) @ Pc[:, 1:, :3, :3]
            g = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).unsqueeze(2).expand(-1, -1, 3, -1, -1).contiguous()
            idx, okc = ttrain.corner_points(img[:, 0], vm, 400, torch.Generator(device=DEV).manual_seed(bi))
            for inp_n, inp in (('rgb', img), ('grey', g)):
                for nm, m in (('v3b', m0), ('t', m1)):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        fused, hs, _, _ = m.encode_seq(inp, c['K'].float(), rot, c['avail'][:, 6].bool())
                        o = m.single(inp, c['K'].float(), fused, [0])
                    e = o['depth_log'].float() - torch.log(pb['depth'].clamp(min=1e-3))
                    ec = torch.gather(e.flatten(1), 1, idx)
                    for b in range(B):
                        if vm[b].sum() < 200 or okc[b].sum() < 50:
                            continue
                        src = 'midair' if int(c['source'][b]) == 1 else tdata.D.DOMAINS[int(c['domain'][b])]
                        acc.setdefault((src, inp_n, nm, 'px'), []).append(float(e[b][vm[b]].median()))
                        acc.setdefault((src, inp_n, nm, 'corner'), []).append(float(ec[b][okc[b]].median()))
    for k in sorted(acc):
        print(k, round(float(np.mean(acc[k])), 3), len(acc[k]))


if __name__ == '__main__':
    main()
