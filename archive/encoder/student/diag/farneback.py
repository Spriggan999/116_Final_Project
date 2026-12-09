"""Farneback flow on the cached val/heldout pairs at 320x240, 160x120, 80x60 (green), pooled to the 80x60 label grid.
    $PY student/diag/farneback.py [split] [max_pairs]   -> student/diag/results/farneback_<split>.json"""
import json, sys
import numpy as np
assert tuple(int(x) for x in np.__version__.split('.')[:2]) >= (2, 3)
import cv2, torch
import torch.nn.functional as F
C = '/dev/shm/encstudent-diag'
DOM = ['room', 'warehouse', 'forest', 'real']
split = sys.argv[1] if len(sys.argv) > 1 else 'val'
N = int(sys.argv[2]) if len(sys.argv) > 2 else 600
D = torch.load(f'{C}/{split}.pt', weights_only=False)
cv2.setNumThreads(4)
acc = {}
idx = [i for i in range(len(D['gap'])) if float(D['fvalid'][i].float().mean()) > 0.05][:N]
for i in idx:
    g1 = D['img1'][i][1].numpy() if D['img1'].shape[1] == 3 else D['img1'][i][..., 1].numpy()
    g2 = D['img2'][i][1].numpy() if D['img2'].shape[1] == 3 else D['img2'][i][..., 1].numpy()
    gt, vf = D['flow'][i].float(), D['fvalid'][i].float()
    row = {}
    for res, sc in (('320', 1), ('160', 2), ('80', 4)):
        a = cv2.resize(g1, (320 // sc, 240 // sc), interpolation=cv2.INTER_AREA) if sc > 1 else g1
        b = cv2.resize(g2, (320 // sc, 240 // sc), interpolation=cv2.INTER_AREA) if sc > 1 else g2
        fb = cv2.calcOpticalFlowFarneback(np.ascontiguousarray(a), np.ascontiguousarray(b), None, 0.5, 3 if sc < 4 else 2, max(5, 21 // sc), 3, 7 if sc < 4 else 5, 1.5 if sc < 4 else 1.1, 0)
        f = torch.from_numpy(fb).permute(2, 0, 1)[None] * sc
        f = F.interpolate(f, size=(60, 80), mode='area' if sc < 4 else 'nearest')[0]
        row[res] = float(((f - gt).norm(dim=0, keepdim=True) * vf).sum())
    row['zero'] = float((gt.norm(dim=0, keepdim=True) * vf).sum()); w = float(vf.sum())
    for key in ('all', DOM[int(D['domain'][i])], 'g%d' % int(D['gap'][i])):
        a = acc.setdefault(key, {'w': 0.0})
        a['w'] += w
        for k, v in row.items():
            a[k] = a.get(k, 0.0) + v
res = {k: {kk: (v / a['w'] if kk != 'w' else int(len(idx))) for kk, v in a.items()} for k, a in acc.items()}
json.dump(res, open(f'/var/tmp/realism-94445/enc/student/diag/results/farneback_{split}.json', 'w'), indent=1)
for k, r in res.items():
    print(f'{split:7s} {k:9s} zero {r["zero"]:.3f}  farneback320 {r["320"]:.3f}  160 {r["160"]:.3f}  80 {r["80"]:.3f}')
