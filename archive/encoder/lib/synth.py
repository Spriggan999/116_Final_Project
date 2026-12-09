"""Synthetic stand-in batch (box room, analytic labels). Owner: encteacher.

Used until enc/lib/dataset.py exists and afterwards as a unit test. All labels are geometrically consistent
(two renders of one scene), so every loss can be driven to ~0 by a working model.

Batch fields (internal names used by model/losses/metrics; lib/adapter.py maps the real loader onto them):
  img1, img2   float [B,3,H,W] in 0..1
  K            float [B,4] fx, fy, cx, cy (pixels, shared by both frames)
  R, t         float [B,3,3], [B,3]: pose of camera 2 in camera 1 (X_c1 = R X_c2 + t), metres
  depth        float [B,1,H,W] z-depth of frame 1, metres; 0 = invalid / sky
  normals      float [B,3,H,W] unit, camera-1 frame (x right, y down, z forward), facing the camera; 0 = invalid
  flow         float [B,2,H,W] frame 1 -> frame 2, pixels (x, y)
  status       long  [B,H,W] 0 VALID, 1 MISS, 2 BEHIND, 3 OUT_OF_FRAME, 4 OCCLUDED
  sem, inst    long  [B,H,W] semantic class (sem_ignore = unlabeled); instance id (0 = none)
  gravity      float [B,3] unit gravity (down) direction in the camera-1 frame
  domain       long  [B]
  avail        dict name -> bool [B] for: depth, normals, flow, status, sem, inst, pose, gravity
"""
import math
import torch
import torch.nn.functional as F


def _rot(axis, ang):
    c, s = torch.cos(ang), torch.sin(ang)
    o, z = torch.ones_like(ang), torch.zeros_like(ang)
    if axis == 'x':
        m = [o, z, z, z, c, -s, z, s, c]
    elif axis == 'y':
        m = [c, z, s, z, o, z, -s, z, c]
    else:
        m = [c, -s, z, s, c, z, z, z, o]
    return torch.stack(m, -1).view(-1, 3, 3)


def _textures(n, size, gen, device):
    """smooth multi-octave colour noise, [n,3,size,size] in 0..1"""
    out = 0
    for i, s in enumerate((4, 8, 16, 32, 64)):
        x = torch.rand(n, 3, s, s, generator=gen).to(device)
        out = out + F.interpolate(x, size=(size, size), mode='bicubic', align_corners=False) * (0.5 ** (i * 0.5))
    out = out - out.amin(dim=(1, 2, 3), keepdim=True)
    return (out / out.amax(dim=(1, 2, 3), keepdim=True)).clamp(0, 1)


def _render(c, Rwc, K, room, tex, H, W, salt):
    """c [B,3], Rwc [B,3,3] (cam->world), K [B,4]. Returns dict of per-pixel maps."""
    B, dev = c.shape[0], c.device
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32),
                          torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
    fx, fy, cx, cy = [K[:, i].view(B, 1, 1) for i in range(4)]
    dc = torch.stack([(u - cx) / fx, (v - cy) / fy, torch.ones(B, H, W, device=dev)], -1)   # z = 1
    dw = torch.einsum('bij,bhwj->bhwi', Rwc, dc)
    Lx, Ly, Hc = [room[:, i].view(B, 1, 1) for i in range(3)]
    cxw, cyw, czw = [c[:, i].view(B, 1, 1) for i in range(3)]
    big = 1e6
    eps = 1e-6
    tf = torch.where(dw[..., 2] < -eps, -czw / dw[..., 2].clamp(max=-eps), torch.full_like(czw + dw[..., 2], big))
    sx = torch.sign(dw[..., 0]); sy = torch.sign(dw[..., 1])
    tx = torch.where(dw[..., 0].abs() > eps, (sx * Lx - cxw) / (dw[..., 0] + (dw[..., 0].abs() <= eps)), torch.full_like(tf, big))
    ty = torch.where(dw[..., 1].abs() > eps, (sy * Ly - cyw) / (dw[..., 1] + (dw[..., 1].abs() <= eps)), torch.full_like(tf, big))
    t = torch.minimum(tf, torch.minimum(tx, ty))
    which = torch.where(tf <= torch.minimum(tx, ty), 0, torch.where(tx <= ty, 1, 2))        # 0 floor 1 xwall 2 ywall
    Xw = c.view(B, 1, 1, 3) + t.unsqueeze(-1) * dw
    sky = (which > 0) & (Xw[..., 2] > Hc) | (t >= big * 0.5)
    zero = torch.zeros_like(t)
    nw = torch.stack([torch.where(which == 1, -sx, zero), torch.where(which == 2, -sy, zero),
                      torch.where(which == 0, torch.ones_like(t), zero)], -1)
    # texture coordinates
    uu = torch.where(which == 0, Xw[..., 0], torch.where(which == 1, Xw[..., 1] + 7.3 * sx, Xw[..., 0] + 3.1 * sy))
    vv = torch.where(which == 0, Xw[..., 1], Xw[..., 2])
    tid = (which > 0).long()                                   # texture 0 floor, 1 wall
    grid = torch.stack([torch.remainder(uu / 2.0, 1.0) * 2 - 1, torch.remainder(vv / 2.0, 1.0) * 2 - 1], -1)
    cols = []
    for k in range(2):
        cols.append(F.grid_sample(tex[:, k], grid, mode='bilinear', padding_mode='border', align_corners=False))
    rgb = torch.where((tid == 0).unsqueeze(1), cols[0], cols[1])
    # floor objects: discs in hashed 1 m cells
    ix = torch.floor(Xw[..., 0]).long(); iy = torch.floor(Xw[..., 1]).long()
    h = (ix * 73856093) ^ (iy * 19349663) ^ salt.view(B, 1, 1)
    h = torch.remainder(h, 1000003)
    rr = (Xw[..., 0] - ix - 0.5) ** 2 + (Xw[..., 1] - iy - 0.5) ** 2
    obj = (which == 0) & (torch.remainder(h, 3) == 0) & (rr < 0.16) & ~sky
    hue = torch.stack([torch.remainder(h, 7) / 6.0, torch.remainder(h // 7, 7) / 6.0, torch.remainder(h // 49, 7) / 6.0], 1)
    rgb = torch.where(obj.unsqueeze(1), 0.35 * rgb + 0.65 * hue, rgb)
    # sky: vertical gradient
    skyc = torch.stack([0.55 + 0 * t, 0.7 + 0 * t, 0.95 - 0.2 * (v / H).expand(B, H, W)], 1)
    rgb = torch.where(sky.unsqueeze(1), skyc, rgb)
    depth = torch.where(sky, zero, t)
    sem = torch.where(sky, 0, torch.where(obj, 3, torch.where(which == 0, 1, 2)))
    inst = torch.where(obj, 1 + torch.remainder(h, 60000), torch.zeros_like(h))
    return dict(rgb=rgb.clamp(0, 1), depth=depth, nw=nw * (~sky).unsqueeze(-1), sem=sem, inst=inst, Xw=Xw, sky=sky)


@torch.no_grad()
def synth_batch(B, H=240, W=320, device='cpu', seed=0, n_domains=3, with_real=True, max_t=0.15, max_rot_deg=4.0):
    gen = torch.Generator().manual_seed(int(seed))
    U = lambda lo, hi, *s: (torch.rand(*s, generator=gen) * (hi - lo) + lo).to(device)
    fov = U(110, 135, B) * math.pi / 180
    fx = (W / 2) / torch.tan(fov / 2)
    K = torch.stack([fx, fx * U(0.98, 1.02, B), W / 2 - 0.5 + U(-4, 4, B), H / 2 - 0.5 + U(-4, 4, B)], 1)
    room = torch.stack([U(2.5, 6, B), U(2.5, 6, B), U(2.2, 3.5, B)], 1)
    c1 = torch.stack([U(-1, 1, B), U(-1, 1, B), U(0.5, 2.0, B)], 1)
    R0 = torch.tensor([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]], device=device)   # columns: cam x,y,z in world
    Rwc1 = _rot('z', U(-math.pi, math.pi, B)) @ R0 @ _rot('x', U(-0.5, 0.35, B)) @ _rot('z', U(-0.15, 0.15, B))
    a = max_rot_deg * math.pi / 180
    dR = _rot('x', U(-a, a, B)) @ _rot('y', U(-a, a, B)) @ _rot('z', U(-a, a, B))
    dt = torch.stack([U(-max_t, max_t, B) * 0.6, U(-max_t, max_t, B) * 0.4, U(-0.3 * max_t, max_t, B)], 1)
    Rwc2 = Rwc1 @ dR
    c2 = c1 + torch.einsum('bij,bj->bi', Rwc1, dt)
    tex = _textures(B * 2, 128, gen, device).view(B, 2, 3, 128, 128)
    salt = torch.randint(0, 1 << 20, (B,), generator=gen).to(device)
    r1 = _render(c1, Rwc1, K, room, tex, H, W, salt)
    r2 = _render(c2, Rwc2, K, room, tex, H, W, salt)
    # flow frame 1 -> 2
    Xc2 = torch.einsum('bji,bhwj->bhwi', Rwc2, r1['Xw'] - c2.view(B, 1, 1, 3))
    z2 = Xc2[..., 2]
    fxv, fyv, cxv, cyv = [K[:, i].view(B, 1, 1) for i in range(4)]
    zs = z2.clamp(min=1e-3)
    u2 = fxv * Xc2[..., 0] / zs + cxv
    v2 = fyv * Xc2[..., 1] / zs + cyv
    v, u = torch.meshgrid(torch.arange(H, device=device, dtype=torch.float32),
                          torch.arange(W, device=device, dtype=torch.float32), indexing='ij')
    flow = torch.stack([u2 - u, v2 - v], 1)
    status = torch.zeros(B, H, W, dtype=torch.long, device=device)
    oof = (u2 < 0) | (u2 > W - 1) | (v2 < 0) | (v2 > H - 1)
    g = torch.stack([u2 / (W - 1) * 2 - 1, v2 / (H - 1) * 2 - 1], -1)
    d2 = F.grid_sample(r2['depth'].unsqueeze(1), g, mode='nearest', padding_mode='border', align_corners=True)[:, 0]
    occ = (z2 > d2 * 1.05 + 0.02) & (d2 > 0)
    status = torch.where(occ, 4, status)
    status = torch.where(oof, 3, status)
    status = torch.where(z2 <= 1e-3, 2, status)
    status = torch.where(r1['sky'], 1, status)
    flow = torch.where((status == 0).unsqueeze(1) | (status == 3).unsqueeze(1) | (status == 4).unsqueeze(1), flow, torch.zeros_like(flow))
    normals = torch.einsum('bji,bhwj->bhwi', Rwc1, r1['nw']).permute(0, 3, 1, 2)
    gravity = torch.einsum('bji,j->bi', Rwc1, torch.tensor([0., 0., -1.], device=device))
    domain = torch.randint(0, n_domains + (1 if with_real else 0), (B,), generator=gen).to(device)
    ones = torch.ones(B, dtype=torch.bool, device=device)
    real = domain == n_domains if with_real else ~ones
    avail = {k: ones & ~real for k in ('depth', 'normals', 'flow', 'status', 'sem', 'inst', 'pose', 'gravity')}
    if n_domains >= 3:      # exercise the masks: domain 2 has no normals / instances (like a public dataset)
        avail['normals'] = avail['normals'] & (domain != 2)
        avail['inst'] = avail['inst'] & (domain != 2)
    return dict(img1=r1['rgb'], img2=r2['rgb'], K=K, R=dR, t=dt, depth=r1['depth'].unsqueeze(1), normals=normals,
                flow=flow, status=status, sem=r1['sem'], inst=r1['inst'], gravity=gravity, domain=domain, avail=avail)


class SynthLoader:
    """Iterable of synthetic batches. n_fixed > 0 cycles through a fixed set (overfit test)."""
    def __init__(self, batch_size, H=240, W=320, device='cuda', seed=0, n_fixed=0, n_batches=10 ** 9, with_real=True):
        self.bs, self.H, self.W, self.device, self.seed = batch_size, H, W, device, seed
        self.n_fixed, self.n_batches, self.with_real = n_fixed, n_batches, with_real
        self.step = 0

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        i = 0
        while i < self.n_batches:
            s = self.seed + (self.step % self.n_fixed if self.n_fixed else self.step)
            self.step += 1
            i += 1
            yield synth_batch(self.bs, self.H, self.W, self.device, seed=s, with_real=self.with_real)
