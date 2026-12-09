"""Per-domain val metrics (same validate() as training) for a v3b-initialised TemporalTeacher (adapters zero -> v3b features), CPU.
python temporal/checks/val_baseline.py [n_batches]"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
torch.set_num_threads(8)
import ttrain
ttrain.DEV = 'cpu'
import tdata
from tmodel import TemporalTeacher
from ttrain import load_model, MultiTaskLoss
def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 25
    init = ttrain.ENC + '/ckpt/teacher-s-v3b/best.pt'
    base, cfg, ck0 = load_model(init, device='cpu')
    cfg.model.decode_frame2 = False
    cfg.loss.w.depth_tc = 0.0
    crit = MultiTaskLoss(cfg); crit.load_state_dict(ck0['crit'])
    m = TemporalTeacher(base).float().eval()
    vl = tdata.clip_loader(cfg.data.index, 'val', 8, 2, seed=123, aug='none', crop_scale=(1.0, 1.0), grey_p=0.0, mblur_p=0.0)
    r = ttrain.validate(m, cfg, crit, vl, n_batches=nb)
    print(json.dumps({k: (float(v) if not isinstance(v, str) else v) for k, v in r.items()}))


if __name__ == '__main__':
    main()
