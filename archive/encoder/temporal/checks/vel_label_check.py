"""CPU check: clip velocity label (ttrain.velocities on chained poses) vs the direction of t of pair (k, k+1) from T_k1_k"""
import sys; sys.path[:0] = ['/var/tmp/realism-94445/enc/temporal', '/var/tmp/realism-94445/enc']
import lib, torch, numpy as np, tdata
import ttrain
ttrain.DEV = 'cpu'
if __name__ == '__main__':
    ds = tdata.ClipDataset('/var/tmp/realism-94445/enc/recovery/main-teacher-v3b.json', 'train', aug='none', crop_scale=(1, 1), grey_p=0, mblur_p=0)
    errs, sps = [], []
    for i in range(0, len(ds), 197):
        c = ds[i]
        T = c['T_k1_k'].unsqueeze(0).double()
        Pc = ttrain.chain_poses(T.float()).double()
        v = ttrain.velocities(Pc, torch.full((1, 4), c['dt']).double())[0]
        R10, t10 = T[0, :, :3, :3], T[0, :, :3, 3]
        t = -torch.einsum('kji,kj->ki', R10, t10)          # position of k+1 in k
        for k in range(4):
            if t[k].norm() > 0.01:
                cos = float((v[k] / v[k].norm()) @ (t[k] / t[k].norm()))
                errs.append(np.degrees(np.arccos(np.clip(cos, -1, 1)))); sps.append(float(v[k].norm()))
    print('velocity label vs pair translation direction: median deg', np.median(errs), '90%', np.percentile(errs, 90), 'speed median', np.median(sps), 'n', len(errs))
