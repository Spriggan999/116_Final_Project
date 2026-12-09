"""IMU-only position by integrating a heading-free velocity net; Sim(3) ATE vs constant position. intpos.py TAG SPLIT..."""
import numpy as np, torch, sys
from velnet import Net
from velnet2 import Data, L
torch.set_num_threads(2)
def umeyama_ate(P, G):
    mp, mg = P.mean(0), G.mean(0); X, Y = P - mp, G - mg
    S = Y.T @ X / len(P); U, D, Vt = np.linalg.svd(S); E = np.eye(3); E[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ E @ Vt; vx = (X ** 2).sum() / len(P); s = (D * np.diag(E)).sum() / vx if vx > 1e-12 else 0
    return np.sqrt((((s * (R @ X.T)).T - Y) ** 2).sum(1).mean())
ck = torch.load(f'{L}/models/{sys.argv[1]}.pt', weights_only=True); a = ck['args']
net = Net(a['win'], a['h'], a['arch']); W = a['win']
net((torch.zeros(2, W, 6)));  net.load_state_dict(ck['state']); net.eval()
for sp in sys.argv[2:]:
    D = Data(sp); d = np.load(f'{L}/cache/{sp}.npz'); F, N = D.A.shape[:2]
    res = {}
    for f in range(F):
        k = torch.arange(W - 1, N); ff = torch.full_like(k, f)
        X, T = D.batch(ff, k, W, dropgz=a.get('dropgz', 0))
        with torch.no_grad(): m, ls = net((X - ck['mu']) / ck['sd'])
        y = D.Y[f, k].numpy(); c, s = np.cos(y), np.sin(y); m = m.numpy()
        vw = np.stack([c * m[:, 0] - s * m[:, 1], s * m[:, 0] + c * m[:, 1], m[:, 2]], -1)
        vw = np.concatenate([np.zeros((W - 1, 3)), vw])          # zero before the window fills
        P = np.cumsum(vw, 0) * 0.05; G = d['pos'][f]
        # gt pos is in camera c0 frame; Sim(3) alignment handles the rotation
        res.setdefault(d['kinds'][f], []).append((umeyama_ate(P, G), np.sqrt(((G - G.mean(0)) ** 2).sum(1).mean())))
    allr = np.array([x for v in res.values() for x in v])
    print(sp, 'net-int ATE', allr[:, 0].mean().round(3), 'const', allr[:, 1].mean().round(3), {k: (np.mean([x[0] for x in v]).round(2), np.mean([x[1] for x in v]).round(2)) for k, v in res.items()})
