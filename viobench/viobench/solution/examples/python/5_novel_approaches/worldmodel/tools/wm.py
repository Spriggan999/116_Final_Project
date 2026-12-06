"""World model + policy by backpropagation through imagined rollouts (SuperMimic-style) for the noise multipliers.

Pieces (see ../README.md):
  data      per-window transitions from real estimator rollouts (collect.py), grouped per flight
  model     deterministic MLP ensemble: (error state, exogenous window inputs, action, flight context) -> next error state
            + failure logit. Trained with a k-step autoregressive loss on recorded action sequences.
  policy    'lin' (21 numbers: constant + speed slope + parallax slope per output) or 'net' (9-H-7 tanh network),
            same forms as the C++ policy (WM_SOFT=1: a = 2 tanh(z / 2)).
  critic    cost-to-go V(error state, exogenous, context), TD(lambda) targets on imagined rollouts.
  policy update: start from real buffer states, imagine H windows through the frozen model with the recorded
            exogenous inputs of that flight (the "reference clip"), minimise sum of per-window costs + V at the end.
"""
import glob
import json
import math
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(int(os.environ.get('WM_THREADS', '6')))
NE = 9 + 7          # endogenous: ep, ev, eth (world), 7 log sigmas
NG = 3 + 6 + 1 + 1  # exogenous: true velocity (world), x0 x1 x2 x4 x7 x8, remaining fraction, |v_true|
NA, NC = 7, 3
CAP = 2.0
LSIG_IDX = [(0, 3), (3, 6), (6, 8), (8, 9), (11, 12), (12, 14), (14, 15)]   # p, v, tilt, yaw, ba_z, bg_xy, bg_z
VEC = [0, 3, 6]     # starts of the 3-vectors rotated by the yaw augmentation (state); exogenous vt at 0


# ---------------------------------------------------------------- data
def load_episode(path):
    d = np.load(path)
    K = len(d['frame'])
    sig = np.maximum(d['sig'], 1e-7)
    ls = np.stack([np.log(np.sqrt((sig[:, a:b] ** 2).mean(1))) for a, b in LSIG_IDX], 1)
    S = np.concatenate([d['ep'], d['ev'], d['eth'], ls], 1)
    x = d['x']
    rem = 1.0 - np.arange(K) / K
    G = np.concatenate([d['vt'], x[:, [0, 1, 2, 4, 7, 8]], rem[:, None], np.linalg.norm(d['vt'], axis=1)[:, None]], 1)
    return dict(S=S.astype(np.float32), G=G.astype(np.float32), A=d['a'].astype(np.float32), X=x.astype(np.float32),
                R=d['r'].astype(np.float32), D=d['done'].astype(np.float32), ctx=d['ctx'].astype(np.float32),
                rmse=float(d['rmse']), K=K, name=Path(path).name.rsplit('__s', 1)[0])


def load_buffer(dirs):
    eps = []
    for d in dirs:
        for p in sorted(glob.glob(f'{d}/*.npz')):
            if '.tmp.' in p:
                continue
            try:
                eps.append(load_episode(p))
            except Exception as e:   # partial file from a killed run
                print('skip', p, e)
    return eps


def house_of(name):          # set__sim-<scene>-NNNN -> scene
    return name.split('__')[1].rsplit('-', 1)[0]


def is_heldout(name):        # ~20 % of scenes, fixed by a hash: world-model accuracy is measured on these flights
    import hashlib
    return int(hashlib.md5(house_of(name).encode()).hexdigest(), 16) % 5 == 0


class Batcher:
    """Stacks episodes into padded tensors for fast window sampling."""
    def __init__(self, eps):
        self.eps = eps
        Kmax = max(e['K'] for e in eps)
        n = len(eps)
        self.S = torch.zeros(n, Kmax, NE); self.G = torch.zeros(n, Kmax, NG); self.A = torch.zeros(n, Kmax, NA)
        self.X = torch.zeros(n, Kmax, 9); self.R = torch.zeros(n, Kmax); self.D = torch.zeros(n, Kmax)
        self.C = torch.zeros(n, NC); self.K = torch.zeros(n, dtype=torch.long); self.W = torch.zeros(n)
        ref = {}
        for e in eps:
            ref.setdefault(e['name'], []).append(e['rmse'])
        for i, e in enumerate(eps):
            k = e['K']
            self.S[i, :k] = torch.from_numpy(e['S']); self.G[i, :k] = torch.from_numpy(e['G'])
            self.A[i, :k] = torch.from_numpy(e['A']); self.X[i, :k] = torch.from_numpy(e['X'])
            self.R[i, :k] = torch.from_numpy(e['R']); self.D[i, :k] = torch.from_numpy(e['D'])
            self.C[i] = torch.from_numpy(e['ctx']); self.K[i] = k
            # objective weight: d mean_f RMSE_f = sum_k r_k / (2 RMSE_f K_f); RMSE_f from this flight's rollouts
            self.W[i] = 1.0 / (2.0 * max(0.3, float(np.median(ref[e['name']]))) * k)

    def sample(self, n, length, rng):
        """n windows of `length` steps (start index t0 with t0 + length < K)."""
        ei = torch.from_numpy(rng.integers(0, len(self.eps), n))
        K = self.K[ei]
        t0 = (torch.from_numpy(rng.random(n)).float() * (K - length - 1).clamp(min=1).float()).long()
        idx = t0[:, None] + torch.arange(length + 1)[None]
        idx = torch.minimum(idx, (K - 1)[:, None])
        g = lambda T: T[ei[:, None], idx]
        return dict(S=g(self.S), G=g(self.G), A=g(self.A), X=g(self.X), R=g(self.R), D=g(self.D), C=self.C[ei],
                    W=self.W[ei], valid=(t0[:, None] + torch.arange(length + 1)[None] < K[:, None]).float())


def yaw_rotate(S, G, phi):
    """Rotate the world-frame vectors about gravity by phi (batch,): the dynamics are invariant to this."""
    c, s = torch.cos(phi), torch.sin(phi)
    while c.dim() < S.dim() - 1:
        c, s = c[..., None], s[..., None]
    def rot(T, i):
        x, y = T[..., i].clone(), T[..., i + 1].clone()
        T[..., i], T[..., i + 1] = c * x - s * y, s * x + c * y
    S, G = S.clone(), G.clone()
    for i in VEC:
        rot(S, i)
    rot(G, 0)
    return S, G


# ---------------------------------------------------------------- model
class Norm(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.register_buffer('mu', torch.zeros(n)); self.register_buffer('sd', torch.ones(n))

    def fit(self, X, iso=()):
        X = X.reshape(-1, X.shape[-1])
        self.mu.copy_(X.mean(0)); self.sd.copy_(X.std(0).clamp(min=1e-4))
        for a, b in iso:   # rotation-augmented vector blocks: zero mean, isotropic scale
            self.mu[a:b] = 0; self.sd[a:b] = X[:, a:b].pow(2).mean().sqrt().clamp(min=1e-4)

    def forward(self, X):
        return (X - self.mu) / self.sd


def mlp(i, o, h, n):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    """Gaussian transition: s' ~ N(s + dsc * mu(z), (dsc * exp(logstd(z)))^2), z = (s, g, a, ctx, s - s_prev); plus a
    failure logit. Vectors in world axes. The estimator's error is a random walk whose step size the multipliers set,
    so the spread (not only the mean) of the next error has to be modelled."""
    def __init__(self, h=128, n=2):
        super().__init__()
        self.ns, self.ng, self.nc = Norm(NE), Norm(NG), Norm(NC)
        self.dsc = Norm(NE)                  # scale of one-step deltas (output units + loss weights)
        self.f = mlp(NE + NG + NA + NC + NE, 2 * NE + 1, h, n)

    def fit_norms(self, B):
        mask = torch.arange(B.S.shape[1])[None] < B.K[:, None]
        S, G = B.S[mask], B.G[mask]
        self.ns.fit(S, iso=[(0, 2), (3, 5), (6, 8)]); self.ng.fit(G, iso=[(0, 2)]); self.nc.fit(B.C)
        m2 = torch.arange(B.S.shape[1] - 1)[None] < (B.K[:, None] - 1)
        dS = (B.S[:, 1:] - B.S[:, :-1])[m2]
        self.dsc.fit(dS, iso=[(0, 2), (3, 5), (6, 8)])
        self.dsc.mu.zero_()

    def dist(self, s, g, a, c, s_prev):
        z = torch.cat([self.ns(s), self.ng(g), a, self.nc(c), self.ns(s) - self.ns(s_prev)], -1)
        o = self.f(z)
        mu = s + o[..., :NE] * self.dsc.sd
        ls = o[..., NE:2 * NE].clamp(-7, 2)
        return mu, ls, o[..., 2 * NE]

    def step(self, s, g, a, c, s_prev, eps=None):
        mu, ls, t = self.dist(s, g, a, c, s_prev)
        if eps is None:
            return mu, t
        return mu + torch.exp(ls) * self.dsc.sd * eps, t


class Ensemble(nn.Module):
    def __init__(self, m=3, **kw):
        super().__init__()
        self.ms = nn.ModuleList([WorldModel(**kw) for _ in range(m)])

    @property
    def dsc(self):
        return self.ms[0].dsc

    def step(self, s, g, a, c, s_prev, eps=None):
        """Mean of the members' means; with eps: a sample from the moment-matched mixture (aleatoric + epistemic)."""
        outs = [m.dist(s, g, a, c, s_prev) for m in self.ms]
        mus = torch.stack([o[0] for o in outs])
        mu = mus.mean(0)
        self.last_epi = mus[..., :3].var(0, unbiased=False).sum(-1)    # members' disagreement on the next position
        t = torch.stack([o[2] for o in outs]).mean(0)
        if eps is None:
            return mu, t
        var = (torch.stack([torch.exp(2 * o[1]) for o in outs]).mean(0) * self.dsc.sd ** 2 + mus.var(0, unbiased=False))
        return mu + var.clamp(min=1e-12).sqrt() * eps, t


def kstep_loss(model, b, k, aug=True):
    """Gaussian NLL of each of the k transitions of the window (teacher forced) + failure BCE."""
    S, G = b['S'], b['G']
    if aug:
        phi = torch.rand(S.shape[0]) * 2 * math.pi
        S, G = yaw_rotate(S, G, phi)
    v = b['valid']
    loss, tl, mse = 0.0, 0.0, 0.0
    for j in range(k):
        sp = S[:, j - 1] if j > 0 else S[:, 0]
        mu, ls, tlog = model.dist(S[:, j], G[:, j], b['A'][:, j], b['C'], sp) if hasattr(model, 'dist') else (None, None, None)
        if mu is None:   # ensemble: report the mean's error
            mu, tlog = model.step(S[:, j], G[:, j], b['A'][:, j], b['C'], sp)
            ls = torch.zeros_like(mu)
        z = (S[:, j + 1] - mu) / model.dsc.sd
        nll = 0.5 * z ** 2 * torch.exp(-2 * ls) + ls
        loss = loss + (nll.mean(-1) * v[:, j + 1]).mean()
        mse = mse + ((z ** 2).mean(-1) * v[:, j + 1]).mean()
        tl = tl + (nn.functional.binary_cross_entropy_with_logits(tlog, b['D'][:, j], reduction='none') * v[:, j + 1]).mean()
    return loss / k, tl / k, mse / k


def train_model(B, Bval, steps=3000, k=8, lr=1e-3, members=3, log=print, init=None, seed=0, h=None, n=None):
    torch.manual_seed(seed)
    ens = Ensemble(members, h=h or int(os.environ.get('WM_H', '128')), n=n or int(os.environ.get('WM_N', '2')))
    if init is not None:
        ens.load_state_dict(init)
    else:
        for m in ens.ms:
            m.fit_norms(B)
    rng = np.random.default_rng(seed)
    opts = [torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5) for m in ens.ms]
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, steps, eta_min=lr * 0.05) for o in opts]
    for it in range(steps):
        for m, o, sc in zip(ens.ms, opts, scheds):
            b = B.sample(256, k, rng)
            l, tl, _ = kstep_loss(m, b, k)
            o.zero_grad(); (l + 0.1 * tl).backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step(); sc.step()
        if it % 500 == 0 or it == steps - 1:
            with torch.no_grad():
                vb = Bval.sample(1024, k, np.random.default_rng(1))
                vl = np.mean([kstep_loss(m, vb, k, aug=False)[0].item() for m in ens.ms])
                _, _, vm = kstep_loss(ens, vb, k, aug=False)
            log(f'model step {it} train nll {l.item():.4f} val nll {vl:.4f} val 1-step mse(norm) {vm.item():.4f}')
    return ens


@torch.no_grad()
def model_accuracy(ens, Bval, horizons=(1, 8, 32)):
    """Held-out flights: per-horizon normalised state error, and position-error R^2 for the open-loop prediction."""
    out = {}
    rng = np.random.default_rng(2)
    for k in horizons:
        b = Bval.sample(2048, k, rng)
        S = b['S']
        s, sp = S[:, 0], S[:, 0]
        for j in range(k):
            s_new, _ = ens.step(s, b['G'][:, j], b['A'][:, j], b['C'], sp)
            sp, s = s, s_new
        tgt = S[:, k]
        v = b['valid'][:, k] > 0
        ep_true, ep_pred, ep0 = tgt[v, :3], s[v, :3], S[v, 0, :3]
        dt, dp = ep_true - ep0, ep_pred - ep0
        r2 = 1 - ((dp - dt) ** 2).sum() / ((dt - dt.mean(0)) ** 2).sum()
        sc = ens.ms[0].dsc.sd
        nerr = (((s[v] - tgt[v]) / sc) ** 2).mean().sqrt()
        # persistence baseline (predict "no change")
        nper = (((S[v, 0] - tgt[v]) / sc) ** 2).mean().sqrt()
        d_ep = (dp - dt).norm(dim=1)
        # spread calibration: the same rollout sampled from the Gaussian transitions
        g = torch.Generator().manual_seed(k)
        s2, sp2 = S[:, 0], S[:, 0]
        for j in range(k):
            s_new, _ = ens.step(s2, b['G'][:, j], b['A'][:, j], b['C'], sp2, torch.randn(s2.shape, generator=g))
            sp2, s2 = s2, s_new
        ds = s2[v, :3] - ep0
        spread = float((ds ** 2).sum(1).mean() / (dt ** 2).sum(1).mean())
        out[k] = dict(sampled_vs_true_ep_delta_power=spread, norm_rmse=float(nerr), persistence=float(nper), ep_delta_r2=float(r2),
                      ep_delta_mae_m=float(d_ep.mean()), ep_delta_true_m=float(dt.norm(dim=1).mean()),
                      eth_yaw_err_deg=float(torch.rad2deg((s[v, 8] - tgt[v, 8]).abs()).mean()))
    return out


# ---------------------------------------------------------------- policy
class Policy(nn.Module):
    def __init__(self, kind='lin', hidden=8, init=None):
        super().__init__()
        self.kind = kind
        if kind == 'lin':
            self.w = nn.Parameter(torch.zeros(NA, 3))      # [b, s, p] per output
        else:
            self.l1 = nn.Linear(9, hidden); self.l2 = nn.Linear(hidden, NA)
            nn.init.normal_(self.l1.weight, std=0.3); nn.init.zeros_(self.l1.bias)
            nn.init.zeros_(self.l2.weight); nn.init.zeros_(self.l2.bias)
        if init is not None:
            self.load_flat(init)

    def forward(self, x):
        if self.kind == 'lin':
            z = self.w[:, 0] + self.w[:, 1] * x[..., 3:4] + self.w[:, 2] * x[..., 0:1]
        else:
            z = self.l2(torch.tanh(self.l1(x)))
        return CAP * torch.tanh(z / CAP)

    def flat(self):   # C layout: lin [b s p]*7 ; net W1[H][9], b1, W2[7][H], b2
        if self.kind == 'lin':
            return self.w.detach().reshape(-1).numpy().astype(float)
        return np.concatenate([self.l1.weight.detach().reshape(-1).numpy(), self.l1.bias.detach().numpy(),
                               self.l2.weight.detach().reshape(-1).numpy(), self.l2.bias.detach().numpy()]).astype(float)

    def load_flat(self, v):
        v = torch.tensor(np.asarray(v, float), dtype=torch.float32)
        with torch.no_grad():
            if self.kind == 'lin':
                self.w.copy_(v.reshape(NA, 3))
            else:
                H = self.l1.out_features
                o = 0
                for t in (self.l1.weight, self.l1.bias, self.l2.weight, self.l2.bias):
                    t.copy_(v[o:o + t.numel()].reshape(t.shape)); o += t.numel()


def features(s, g, x_rec):
    """The C++ features from an (imagined) state: speed from true velocity + velocity error, sigmas from the state."""
    x = x_rec.clone()
    vest = (g[..., 0:3] + s[..., 3:6]).norm(dim=-1)
    x[..., 3] = (vest / 2.0).clamp(max=5)
    x[..., 5] = (torch.exp(s[..., 15]) / 0.02).clamp(max=5)          # bg_z sigma
    x[..., 6] = (torch.exp(s[..., 10]) / 0.5).clamp(max=5)           # rms velocity sigma
    return x


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.ns, self.ng, self.nc = Norm(NE), Norm(NG), Norm(NC)
        self.f = mlp(NE + NG + NC + 1, 1, 128, 2)

    def forward(self, s, g, c):
        # rotation-invariant inputs only through norms of the vectors would be cleaner; the augmentation covers it
        ep2 = (s[..., 0:3] ** 2).sum(-1, keepdim=True)
        return self.f(torch.cat([self.ns(s), self.ng(g), self.nc(c), ep2], -1)).squeeze(-1)


def imagine(ens, pol, b, H, fail_cost=25.0, explore=0.0, stochastic=True, pess=0.0):
    """Roll the frozen model H windows from the batch's real start states with the recorded exogenous inputs."""
    S, G, X = b['S'], b['G'], b['X']
    s, sp = S[:, 0], S[:, 0]
    surv = torch.ones(S.shape[0])
    costs, states, survs = [], [s], [surv]
    for j in range(H):
        x = features(s, G[:, j], X[:, j]) if j > 0 else X[:, 0]
        a = pol(x)
        if explore > 0:
            a = a + explore * torch.randn_like(a)
        s_new, tlog = ens.step(s, G[:, j], a, b['C'], sp, torch.randn_like(s) if stochastic else None)
        p_fail = torch.sigmoid(tlog)
        r = 0.5 * ((s[:, :3] ** 2).sum(-1) + (s_new[:, :3] ** 2).sum(-1))       # window's mean squared position error
        v = b['valid'][:, j + 1]
        if pess > 0:   # MOPO-style pessimism: cost + pess * (ensemble std of the next position, m)
            r = r + pess * ens.last_epi.clamp(min=1e-12).sqrt()
        costs.append(v * b['W'] * (surv * (1 - p_fail) * r + surv * p_fail * fail_cost))
        surv = surv * (1 - p_fail)
        sp, s = s, s_new
        states.append(s); survs.append(surv)
    return costs, states, survs


def train_policy(ens, pol, crit, B, steps, H=32, gamma=0.99, lam=0.95, lr=3e-3, log=print, seed=0, bsz=512,
                 pess=0.0, trust=0.0):
    import copy
    pol_old = copy.deepcopy(pol)
    for q in pol_old.parameters():
        q.requires_grad_(False)
    for p in ens.parameters():
        p.requires_grad_(False)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(pol.parameters(), lr=lr, betas=(0.9, 0.95))
    copt = torch.optim.Adam(crit.parameters(), lr=1e-3)
    if crit.ns.sd.sum() == NE:     # first use: input normalisation from the data
        mask = torch.arange(B.S.shape[1])[None] < B.K[:, None]
        crit.ns.fit(B.S[mask], iso=[(0, 2), (3, 5), (6, 8)]); crit.ng.fit(B.G[mask], iso=[(0, 2)]); crit.nc.fit(B.C)
    hist = []
    for it in range(steps):
        b = B.sample(bsz, H, rng)
        phi = torch.rand(bsz) * 2 * math.pi
        b['S'], b['G'] = yaw_rotate(b['S'], b['G'], phi)
        costs, states, survs = imagine(ens, pol, b, H, pess=pess)
        Gidx = b['G'][:, H]
        vH = crit(states[H], Gidx, b['C'])
        disc = torch.tensor([gamma ** j for j in range(H)])
        J = (torch.stack(costs, 1) * disc).sum(1) + gamma ** H * survs[H] * b['valid'][:, H] * vH
        loss = J.mean()
        if trust > 0:   # trust region: stay near the policy that collected this iteration's data (real buffer features)
            Xr = b['X'].reshape(-1, 9)
            loss = loss + trust * ((pol(Xr) - pol_old(Xr)) ** 2).sum(-1).mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
        # critic: TD(lambda) targets on the (detached) imagined rollout, 5 epochs x 4 minibatches
        with torch.no_grad():
            Ss = torch.stack(states, 1)                  # (n, H+1, NE)
            Gs = b['G'][:, :H + 1]
            V = crit(Ss, Gs, b['C'][:, None].expand(-1, H + 1, -1))
            c = torch.stack(costs, 1)
            ret = torch.zeros_like(V)
            ret[:, H] = V[:, H] * b['valid'][:, H]
            for j in range(H - 1, -1, -1):
                ret[:, j] = c[:, j] + gamma * b['valid'][:, j + 1] * ((1 - lam) * V[:, j + 1] + lam * ret[:, j + 1])
        for _ in range(5):
            perm = torch.randperm(bsz)
            for mb in perm.chunk(4):
                pv = crit(Ss[mb, :H], Gs[mb, :H], b['C'][mb, None].expand(-1, H, -1))
                cl = ((pv - ret[mb, :H]) ** 2).mean()
                copt.zero_grad(); cl.backward(); nn.utils.clip_grad_norm_(crit.parameters(), 1.0); copt.step()
        hist.append(float(loss))
        if it % 50 == 0 or it == steps - 1:
            log(f'policy step {it} J {np.mean(hist[-50:]):.4f} critic {cl.item():.5f} '
                f'mult(x=mean) {np.round(np.exp(pol(b["X"][:, 0]).mean(0).detach().numpy()), 3).tolist()}')
    for p in ens.parameters():
        p.requires_grad_(True)
    return hist


@torch.no_grad()
def imagined_flight_ate(ens, B, pol=None, const=None, start=0, samples=8, seed=0):
    """Open-loop imagination of whole flights (batched) from window `start` with the recorded exogenous inputs:
    predicted RMSE per flight for a policy, constant log multipliers, or (neither) the recorded actions."""
    gen = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(max(1, samples)):
        out.append(_imagined_once(ens, B, pol, const, start, gen if samples > 0 else None))
    return np.mean(out, 0)


def _imagined_once(ens, B, pol, const, start, gen):
    n, Kmax = B.S.shape[0], B.S.shape[1]
    s = B.S[:, start]; sp = s
    se = [(s[:, :3] ** 2).sum(-1)]
    for j in range(start, Kmax - 1):
        if const is not None:
            a = torch.tensor(const, dtype=torch.float32)[None].expand(n, -1)
        elif pol is not None:
            a = pol(features(s, B.G[:, j], B.X[:, j]) if j > start else B.X[:, start])
        else:
            a = B.A[:, j]
        eps = torch.randn(s.shape, generator=gen) if gen is not None else None
        s_new, _ = ens.step(s, B.G[:, j], a, B.C, sp, eps)
        sp, s = s, s_new
        se.append((s[:, :3] ** 2).sum(-1))
    se = torch.stack(se, 1)
    m = (torch.arange(start, Kmax)[None] < B.K[:, None]).float()
    return ((se * m).sum(1) / m.sum(1)).sqrt().numpy()
