"""Resumable SuperMimic-style loop: collect real rollouts -> fit world model -> improve policy in imagination.

    python run.py loop --name lin --policy lin --iters 8          # resumes where it stopped (state in runs/<name>)
    python run.py dev  --name lin                                  # every iteration's policy on the dev sets (real, cached)
    python run.py acc  --name lin --iter 3                         # world-model accuracy on held-out flights
    python run.py export --name lin --iter 3 --header ../policy_wm_lin.h

Everything lives under $WM_ROOT (default /var/tmp/realism-<uid>/wm): data/, runs/<name>/ (models, policies, log).
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import collect  # noqa: E402
import wm       # noqa: E402

ROOT = Path(os.environ.get('WM_ROOT', f'/var/tmp/realism-{os.getuid()}/wm'))
BIN = {'lin': ROOT / 'bin/host_wm_lin', 'net': ROOT / 'bin/host_wm_net8'}
POOL_SETS = ['train-hard', 'train-med', 'train-xfast', 'bias3-xfast', 'bias3-xxfast', 'hssd3', 'normal-dev2']
POOL_EXCL = [f'ProcTHOR-Train-{h}-' for h in range(164, 170)]      # rooms used by the realistic test set
DEV_SETS = ['agile-hard-dev', 'agile-xfast-dev', 'normal-dev'] + sorted(
    p.name for p in collect.FEEDS.iterdir() if p.name.startswith('rd-'))
TEST_SETS = ['agile-hard-test', 'agile-xfast-test', 'fresh-hard', 'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast'] + sorted(
    p.name for p in collect.FEEDS.iterdir() if p.name.startswith('rt-'))
WORKERS = int(os.environ.get('WM_WORKERS', '6'))


def log_to(path):
    def log(msg):
        line = f'[{time.strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(path, 'a') as f:
            f.write(line + '\n')
    return log


def pool_flights():
    return collect.flights_of(POOL_SETS, POOL_EXCL)


def save_w(path, w):
    Path(path).write_text(' '.join(f'{v:.10g}' for v in w))


def load_w(path):
    return np.array([float(v) for v in Path(path).read_text().split()])


def rmse_eval(binary, wfile, flights):
    """Noise-free real replays (no logging), cached per (binary, weights, flight)."""
    key = hashlib.sha1(Path(binary).read_bytes() + Path(wfile).read_bytes()).hexdigest()[:16]
    cache = ROOT / 'evalcache' / key
    cache.mkdir(parents=True, exist_ok=True)

    def one(f):
        c = cache / f'{f.parent.name}__{f.name}'
        if c.exists():
            return float(c.read_text())
        r = subprocess.run([str(binary), str(f)], capture_output=True, text=True,
                           env=dict(os.environ, LEARN_WFILE=str(wfile)), timeout=900)
        try:
            v = float(r.stdout.split()[1])
        except (IndexError, ValueError):
            v = float('nan')
        c.write_text(repr(v))
        return v
    with ThreadPoolExecutor(WORKERS) as pool:
        return np.array(list(pool.map(one, flights)))


def loop(a):
    rd = ROOT / 'runs' / a.name
    rd.mkdir(parents=True, exist_ok=True)
    log = log_to(rd / 'log.txt')
    stf = rd / 'state.json'
    st = json.loads(stf.read_text()) if stf.exists() else dict(iter=0, stage='collect', rollouts=0, wall=0.0,
                                                                 policy=a.policy, hidden=a.hidden)
    flights = pool_flights()
    nw = 3 * wm.NA if a.policy == 'lin' else a.hidden * 9 + a.hidden + wm.NA * a.hidden + wm.NA
    if not (rd / 'p0.txt').exists():
        if a.init:
            save_w(rd / 'p0.txt', load_w(a.init))
        else:   # outputs exactly zero (multipliers 1 = v9_adapted); the network's first layer is random so it can learn
            torch.manual_seed(0)
            save_w(rd / 'p0.txt', wm.Policy(a.policy, a.hidden).flat())
    binary = BIN[a.policy]
    while st['iter'] < a.iters:
        i = st['iter']
        t0 = time.time()
        pw = rd / f'p{i}.txt'
        if st['stage'] == 'collect':
            # iteration 0 with zero weights is the same for every run: shared directory
            shared = (i == 0 and not a.init and a.seed == 0)
            dd = ROOT / 'data' / ('it0_zero' if shared else f'{a.name}_it{i}')
            seeds = [1000 * i + 100000 * a.seed + s for s in range(a.seeds)]
            r = collect.collect(binary, pw, flights, seeds, a.expl0 if i == 0 else a.expl, a.hold, dd, WORKERS)
            rc = collect.collect(binary, pw, flights, [0], 0.0, a.hold, ROOT / 'data' / f'{a.name}_it{i}_clean', WORKERS)
            held = np.array([wm.is_heldout(f'{f.parent.name}__{f.name}') for f in flights])
            st['rollouts'] += len(r) + len(rc)
            st.setdefault('real', []).append(dict(iter=i, train_clean=float(np.nanmean(rc[~held])),
                                                  heldout_clean=float(np.nanmean(rc[held])), explore=float(np.nanmean(r))))
            log(f'iter {i} collect: {len(r)} noisy + {len(rc)} clean rollouts; real clean mean RMSE train '
                f'{np.nanmean(rc[~held]):.4f} held-out-flights {np.nanmean(rc[held]):.4f} (noisy {np.nanmean(r):.4f})')
            st['stage'] = 'model'
        elif st['stage'] == 'model':
            dirs = sorted(str(p) for p in (ROOT / 'data').iterdir()
                          if p.is_dir() and (p.name == 'it0_zero' and not a.init and a.seed == 0 or p.name.startswith(f'{a.name}_it')))
            eps = wm.load_buffer(dirs)
            tr = [e for e in eps if not wm.is_heldout(e['name'])]
            va = [e for e in eps if wm.is_heldout(e['name'])]
            log(f'iter {i} model: {len(tr)} train episodes ({sum(e["K"] for e in tr)} windows), {len(va)} held-out')
            prev = rd / f'model{i - 1}.pt'
            init = torch.load(prev) if prev.exists() else None
            ens = wm.train_model(wm.Batcher(tr), wm.Batcher(va), steps=a.model_steps if init is None else a.model_steps_warm,
                                 log=log, init=init, seed=i + 100 * a.seed)
            torch.save(ens.state_dict(), rd / f'model{i}.pt')
            st['stage'] = 'policy'
        elif st['stage'] == 'policy':
            dirs = sorted(str(p) for p in (ROOT / 'data').iterdir()
                          if p.is_dir() and (p.name == 'it0_zero' and not a.init and a.seed == 0 or p.name.startswith(f'{a.name}_it')))
            eps = [e for e in wm.load_buffer(dirs) if not wm.is_heldout(e['name'])]
            B = wm.Batcher(eps)
            ens = wm.Ensemble(3)
            ens.load_state_dict(torch.load(rd / f'model{i}.pt'))
            pol = wm.Policy(a.policy, a.hidden, init=load_w(pw))
            crit = wm.Critic()
            if (rd / 'critic.pt').exists():
                crit.load_state_dict(torch.load(rd / 'critic.pt'))
            wm.train_policy(ens, pol, crit, B, a.policy_steps, H=a.horizon, lr=a.lr, log=log, seed=i + 100 * a.seed, pess=a.pess, trust=a.trust)
            torch.save(crit.state_dict(), rd / 'critic.pt')
            save_w(rd / f'p{i + 1}.txt', pol.flat())
            st['stage'] = 'collect'
            st['iter'] = i + 1
        st['wall'] += time.time() - t0
        stf.write_text(json.dumps(st, indent=1))
    # final clean evaluation of the last policy on the pool
    log(f'done: {st["iter"]} iterations, {st["rollouts"]} real rollouts, wall {st["wall"]:.0f} s')


def dev(a):
    rd = ROOT / 'runs' / a.name
    st = json.loads((rd / 'state.json').read_text())
    binary = BIN[st['policy']]
    sets = a.sets or DEV_SETS
    fl = collect.flights_of(sets)
    ref = rmse_eval(ROOT / 'bin/host_wm_linhard', ROOT / 'learned_lin.txt', fl)    # learned_lin (CMA-ES)
    base = rmse_eval(ROOT / 'bin/host_wm_lin', ROOT / 'zero.txt', fl)              # v9_adapted
    print(f'{len(fl)} flights: v9_adapted {np.mean(base):.4f}  learned_lin {np.mean(ref):.4f}')
    its = sorted(int(p.stem[1:]) for p in rd.glob('p*.txt'))
    res = {}
    for i in its:
        v = rmse_eval(binary, rd / f'p{i}.txt', fl)
        d, d0 = v - ref, v - base
        res[i] = dict(mean=float(v.mean()), vs_lin=float(d.mean()), se_lin=float(d.std(ddof=1) / np.sqrt(len(d))),
                      better_lin=int((d < 0).sum()), vs_v9=float(d0.mean()), se_v9=float(d0.std(ddof=1) / np.sqrt(len(d))),
                      better_v9=int((d0 < 0).sum()))
        print(f'p{i}: mean {v.mean():.4f}  vs learned_lin {d.mean():+.4f} (se {res[i]["se_lin"]:.4f}, better {res[i]["better_lin"]}/{len(d)})'
              f'  vs v9_adapted {d0.mean():+.4f} (se {res[i]["se_v9"]:.4f}, better {res[i]["better_v9"]}/{len(d)})')
    if a.per_set:
        for s in sets:
            f2 = collect.flights_of([s])
            print(s, len(f2), ' '.join(f'p{i}:{rmse_eval(binary, rd / f"p{i}.txt", f2).mean():.3f}' for i in its),
                  f'lin:{rmse_eval(ROOT / "bin/host_wm_linhard", ROOT / "learned_lin.txt", f2).mean():.3f}',
                  f'v9:{rmse_eval(ROOT / "bin/host_wm_lin", ROOT / "zero.txt", f2).mean():.3f}')
    (rd / f'dev_{a.tag}.json').write_text(json.dumps(res, indent=1))


def acc(a):
    rd = ROOT / 'runs' / a.name
    dirs = sorted(str(p) for p in (ROOT / 'data').iterdir() if p.is_dir() and
                  (p.name == 'it0_zero' or p.name.startswith(f'{a.name}_it')))
    va = [e for e in wm.load_buffer(dirs) if wm.is_heldout(e['name'])]
    ens = wm.Ensemble(3)
    ens.load_state_dict(torch.load(rd / f'model{a.iter}.pt'))
    Bv = wm.Batcher(va)
    out = wm.model_accuracy(ens, Bv)
    print(json.dumps(out, indent=1))
    (rd / f'acc{a.iter}.json').write_text(json.dumps(out, indent=1))


def export(a):
    rd = ROOT / 'runs' / a.name
    st = json.loads((rd / 'state.json').read_text())
    w = load_w(rd / f'p{a.iter}.txt')
    rows = ',\n    '.join(', '.join(f'{v:.10g}' for v in w[i:i + 9]) for i in range(0, len(w), 9))
    what = ('linear model: [constant, speed slope, parallax slope] per output (LEARN_LIN=1 WM_SOFT=1)' if st['policy'] == 'lin'
            else f'network: W1 [{st["hidden"]}][9], b1, W2 [7][{st["hidden"]}], b2 (LEARN_LH={st["hidden"]} WM_SOFT=1)')
    Path(a.header).write_text(f'// World-model policy ({a.name}, iteration {a.iter}), {what}\n'
                              f'static const double LW[{len(w)}] = {{\n    {rows}}};\n')
    print('wrote', a.header)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['loop', 'dev', 'acc', 'export'])
    ap.add_argument('--name', required=True)
    ap.add_argument('--policy', default='lin', choices=['lin', 'net'])
    ap.add_argument('--hidden', type=int, default=8)
    ap.add_argument('--init')
    ap.add_argument('--iters', type=int, default=8)
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--expl0', type=float, default=0.5)
    ap.add_argument('--expl', type=float, default=0.3)
    ap.add_argument('--hold', type=int, default=4)
    ap.add_argument('--model-steps', type=int, default=3000)
    ap.add_argument('--model-steps-warm', type=int, default=1500)
    ap.add_argument('--policy-steps', type=int, default=300)
    ap.add_argument('--horizon', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--pess', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=0, help='replicate runs: model / policy / exploration seeds')
    ap.add_argument('--trust', type=float, default=0.0)
    ap.add_argument('--iter', type=int, default=0)
    ap.add_argument('--header')
    ap.add_argument('--sets', nargs='*')
    ap.add_argument('--tag', default='dev')
    ap.add_argument('--per-set', action='store_true')
    a = ap.parse_args()
    {'loop': loop, 'dev': dev, 'acc': acc, 'export': export}[a.cmd](a)


if __name__ == '__main__':
    main()
