"""triangulate(GT flow, K, GT pose) must reproduce GT depth on shard pairs (convention check of ttrain.triangulate)"""
import sys; sys.path[:0] = ['/var/tmp/realism-94445/enc/temporal', '/var/tmp/realism-94445/enc']
import lib, torch
from ttrain import triangulate
from embed_eval import loader, get_batch
from eval import load_model
if __name__ == '__main__':
    _, cfg, _ = load_model('/var/tmp/realism-94445/enc/ckpt/teacher-s-v3b/best.pt')
    dl = loader(cfg.data.index, 'val', 64, False, 0, domains=['room', 'warehouse', 'forest'])
    for raw in dl:
        b = get_batch(raw, cfg)
        z, par = triangulate(b['flow'].float(), b['K'], b['R'].float(), b['t'].float())
        ok = (z > 0) & (par > 1) & (b['depth'] > 0) & (b['status'] == 0).unsqueeze(1) & b['avail']['flow'].view(-1, 1, 1, 1)
        e = torch.log(z.clamp(min=.1)) - torch.log(b['depth'].clamp(min=1e-3))
        for i in range(12):
            m = ok[i]
            if m.sum() > 100:
                print('gap', int(b['gap'][i]), 'median ln(tri/gt)', round(float(e[i][m].median()), 3), 'med |e|', round(float(e[i][m].abs().median()), 3), int(m.sum()))
        break
