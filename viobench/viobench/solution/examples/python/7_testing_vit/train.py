"""Train the H-Net ViT (+ temporal Transformer with --window W > 0) on the train split; select on whole-flight
unaligned ATE of the val split.

    python train.py NAME [--window 16 --init /var/tmp/vit-<uid>/v1/best.pt] [--steps 30000] [--batch 128] [--lr 5e-4] [--d1 256] [--main 6] [--n-target 6] ...
Checkpoints and logs: /var/tmp/vit-<uid>/NAME/{best.pt,last.pt,log.jsonl}
"""
import argparse, json, math, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import data, evaluate as ev, model as M

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--steps', type=int, default=30000); ap.add_argument('--batch', type=int, default=128)
ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--wd', type=float, default=0.05)
ap.add_argument('--outer-lr', type=float, default=2.0, help='LR multiplier of encoder/decoder/router (paper: outer stages faster)')
ap.add_argument('--alpha', type=float, default=0.03, help='ratio-loss weight')
ap.add_argument('--rot-w', type=float, default=1.0)
ap.add_argument('--d0', type=int, default=64); ap.add_argument('--d1', type=int, default=256)
ap.add_argument('--enc', type=int, default=2); ap.add_argument('--main', type=int, default=6); ap.add_argument('--dec', type=int, default=2)
ap.add_argument('--heads', type=int, default=8); ap.add_argument('--n-target', type=float, default=6.0)
ap.add_argument('--kmax', type=int, default=400)
ap.add_argument('--drop', type=float, default=0.0); ap.add_argument('--flip', type=float, default=0.0, help='probability of a horizontal mirror (labels and IMU transformed)')
ap.add_argument('--eval-every', type=int, default=3000); ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--window', type=int, default=0, help='temporal window (0 = per-frame model)')
ap.add_argument('--t-layers', type=int, default=3); ap.add_argument('--aux', type=float, default=0.5, help='weight of the backbone head loss')
ap.add_argument('--init', help='checkpoint whose backbone initializes this model')
ap.add_argument('--freeze-backbone', action='store_true', help='temporal model: train only the temporal part')
ap.add_argument('--seq', type=int, default=0, help='per-frame model trained on runs of SEQ consecutive pairs (with --traj-w)')
ap.add_argument('--traj-w', type=float, default=0.0, help='weight of the short-trajectory position loss (ATE over SEQ frames)')
ap.add_argument('--disp-w', type=float, default=0.0, help='weight of the window-displacement loss (temporal model)')
ap.add_argument('--train-split', default='train', help="e.g. 'train+gen' (data.SPLITS keys joined by +)")
a = ap.parse_args()

torch.manual_seed(a.seed); np.random.seed(a.seed)
out = Path(f'/var/tmp/vit-{os.getuid()}') / a.name; out.mkdir(parents=True, exist_ok=True)
log = open(out / 'log.jsonl', 'a')
config = dict(d0=a.d0, d1=a.d1, enc=a.enc, main=a.main, dec=a.dec, heads=a.heads, n_target=a.n_target, kmax=a.kmax, drop=a.drop)
if a.window:
    config = dict(config, window=a.window, t_layers=a.t_layers)

t0 = time.time()
train = data.PairSet(data.load_split(a.train_split))
val_flights = data.load_split('val')
print(f'train pairs {len(train)}  val flights {len(val_flights)}  load {time.time() - t0:.0f}s', flush=True)

net = (M.TemporalHNet(**config) if a.window else M.HNetViT(**config)).cuda()
if a.init:
    sd = torch.load(a.init, map_location='cuda')['model']
    sd = {k[len('backbone.'):]: v for k, v in sd.items()} if any(k.startswith('backbone.') for k in sd) else sd
    (net.backbone if a.window else net).load_state_dict(sd); print('init from', a.init, flush=True)
if a.freeze_backbone:
    for p_ in net.backbone.parameters():
        p_.requires_grad_(False)
def top(n):
    n = n[len('backbone.'):] if n.startswith('backbone.') else n
    return n.split('.')[0]
outer = [p for n, p in net.named_parameters() if p.requires_grad and top(n) in ('patch', 'pos', 'enc', 'enc_norm', 'wq', 'wk', 'resid', 'dec', 'dec_norm')]
inner = [p for n, p in net.named_parameters() if p.requires_grad and top(n) not in ('patch', 'pos', 'enc', 'enc_norm', 'wq', 'wk', 'resid', 'dec', 'dec_norm')]
opt = torch.optim.AdamW([g for g in (dict(params=outer, lr_mult=a.outer_lr), dict(params=inner, lr_mult=1.0)) if g['params']], lr=a.lr,
                        betas=(0.9, 0.95), weight_decay=a.wd)
warm = 1000


def lr_at(s):   # warmup, then cosine to 2%
    if s < warm:
        return a.lr * s / warm
    return a.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * (s - warm) / (a.steps - warm))))


def augment(img):
    """Per-frame gain/offset (exposure changes) and pixel noise; returns float."""
    x = img.float()
    B = x.shape[0]
    gain = torch.exp(torch.randn(B, 2, 1, 1, device=x.device) * 0.1)
    off = torch.randn(B, 2, 1, 1, device=x.device) * 8
    return (x * gain + off + torch.randn_like(x) * 2.0).clamp(0, 255)


# Horizontal mirror: camera x flips. With R_ci fixed ([[0,-1,0],[0,0,-1],[1,0,0]], checked in every feed) that is a flip
# of body y: accel (ax, -ay, az), gyro (-gx, gy, -gz) (axial vector); labels vel (-vx, vy, vz), rot (wx, -wy, -wz).
IMU_FLIP = torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], device='cuda')
LAB_V = torch.tensor([-1.0, 1.0, 1.0], device='cuda'); LAB_R = torch.tensor([1.0, -1.0, -1.0], device='cuda')


def so3_exp(w):
    """(..., 3) -> (..., 3, 3) Rodrigues."""
    th = w.norm(dim=-1, keepdim=True).clamp(min=1e-9); k = w / th; th = th[..., None]
    K = torch.zeros(*w.shape[:-1], 3, 3, device=w.device)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -k[..., 2], k[..., 1], -k[..., 0]
    K = K - K.transpose(-1, -2)
    return torch.eye(3, device=w.device) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def window_disp(vel, rot, dt=0.05):
    """Displacement over each window in the first frame's axes, chaining the TRUE rotations: (B, W, 3) -> (B, 3)."""
    B, W, _ = vel.shape
    R = torch.eye(3, device=vel.device).expand(B, 3, 3); d = torch.zeros(B, 3, device=vel.device)
    E = so3_exp(rot * dt)
    for k in range(W):
        d = d + (R @ vel[:, k, :, None])[..., 0] * dt
        R = R @ E[:, k]
    return d


def trajectory(vel, rot, dt=0.05):
    """Positions after each pair, integrating (vel, rot) from identity: (B, S, 3) -> (B, S, 3), start-frame axes."""
    B, S, _ = vel.shape
    R = torch.eye(3, device=vel.device).expand(B, 3, 3); p = torch.zeros(B, 3, device=vel.device); out = []
    E = so3_exp(rot * dt)
    for k in range(S):
        p = p + (R @ vel[:, k, :, None])[..., 0] * dt
        R = R @ E[:, k]
        out.append(p)
    return torch.stack(out, 1)


def mirror(img, imu, vel, rot, per):
    """Flip a random subset (whole windows of `per` pairs) of the batch."""
    n = img.shape[0] // per
    f = (torch.rand(n, device='cuda') < a.flip).repeat_interleave(per)
    img = torch.where(f[:, None, None, None], img.flip(-1), img)
    imu = torch.where(f[:, None, None], imu * IMU_FLIP, imu)
    vel = torch.where(f[:, None], vel * LAB_V, vel); rot = torch.where(f[:, None], rot * LAB_R, rot)
    return img, imu, vel, rot


best = float('inf'); step = 0; acc = {}
SEQ = a.window or a.seq
starts = train.window_starts(SEQ) if SEQ else None
nwin = a.batch // SEQ if SEQ else 0
while step < a.steps:
    if SEQ:
        s = starts[np.random.randint(0, len(starts), nwin)]
        img, imu, fx, vel, rot = [torch.as_tensor(v).cuda(non_blocking=True) for v in train.windows(s, SEQ)]
    else:
        idx = np.random.randint(0, len(train), a.batch)
        img, imu, fx, vel, rot = [torch.as_tensor(v).cuda(non_blocking=True) for v in train.batch(idx)]
    if a.flip > 0:
        img, imu, vel, rot = mirror(img, imu, vel, rot, SEQ or 1)
    for g in opt.param_groups:
        g['lr'] = lr_at(step) * g['lr_mult']
    with torch.autocast('cuda', torch.bfloat16):
        if a.window:
            v, r, ratio, st = net(augment(img), imu, fx, nwin, a.window)
        else:
            v, r, ratio, st = net(augment(img), imu, fx)
    if a.window:
        vel = vel.view(nwin, a.window, 3); rot = rot.view(nwin, a.window, 3)
        aux = (F.smooth_l1_loss(st['v0'], vel, beta=0.1) + a.rot_w * F.smooth_l1_loss(st['r0'], rot, beta=0.1)) if not a.freeze_backbone else torch.zeros((), device='cuda')
    else:
        aux = torch.zeros((), device='cuda')
    lv = F.smooth_l1_loss(v, vel, beta=0.1); lr_ = F.smooth_l1_loss(r, rot, beta=0.1)
    loss = lv + a.rot_w * lr_ + a.alpha * ratio + a.aux * aux
    if a.seq and a.traj_w > 0:     # RMS position error along the integrated run (m), relative to its start
        pv, pr = v.float().view(nwin, a.seq, 3), r.float().view(nwin, a.seq, 3)
        gv, gr = vel.view(nwin, a.seq, 3), rot.view(nwin, a.seq, 3)
        lt = (trajectory(pv, pr) - trajectory(gv, gr)).pow(2).sum(-1).add(1e-8).sqrt().mean()
        loss = loss + a.traj_w * lt
        aux = lt.detach()
    if a.window and a.disp_w > 0:   # mean window velocity (m/s): penalizes consistent speed bias
        T_w = a.window * 0.05
        ld = F.smooth_l1_loss(window_disp(v.float(), rot) / T_w, window_disp(vel, rot) / T_w, beta=0.05)
        loss = loss + a.disp_w * ld
    opt.zero_grad(set_to_none=True); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
    for k, x in dict(loss=loss, vel=lv, rot=lr_, aux=aux, ratio=ratio, chunks=st['chunks'], F=st['F']).items():
        acc[k] = acc.get(k, 0.0) + float(x.detach())
    if step % 200 == 0:
        rec = {k: x / 200 for k, x in acc.items()}; acc = {}
        rec.update(step=step, lr=lr_at(step), t=round(time.time() - t0))
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
    if step % a.eval_every == 0 or step == a.steps:
        rows = ev.evaluate(net, val_flights); s = ev.summary(rows)
        rec = dict(step=step, val=s['mean'], groups={k: v for k, v in s.items() if k != 'mean'}, t=round(time.time() - t0))
        print('VAL', json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
        score = min(s['mean'][k] for k in ('net', 'gyro', 'fused'))
        ck = dict(model=net.state_dict(), config=config, step=step, val=s, args=vars(a))
        torch.save(ck, out / 'last.pt')
        if score < best:
            best = score; torch.save(ck, out / 'best.pt')
print('best val ATE', best)
