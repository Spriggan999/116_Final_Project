#!/usr/bin/env python3
"""GP Bayesian optimisation of compile-time flags of vins_mini / vins_fast (host replay, resumable).

    python bo.py mini run --budget 100        # evaluations so far are read back from logs/mini.jsonl (resumable)
    python bo.py mini report                  # GP posterior: best configurations, length scales, noise
    python bo.py mini eval --flags "-DSIG_PX=0.6 ..." --sets test --name cand1   # score one configuration on other sets

One evaluation = host build of solution.cpp with the reference flags plus the searched flags (g++, wasm SIMD emulated
lane by lane: same outputs as the sandbox) + replay of the DEV flights. Objective = mean over scene kinds (rooms 0.5,
warehouses 0.25, forests 0.25) of the mean per-flight log unaligned ATE (robust to single blow-ups); reported also as
the change against the reference build. Model: GP, Matern 5/2 with ARD length scales on the unit cube (log-scaled
flags), learned white noise; acquisition: expected improvement over the best posterior mean of the evaluated points
(noisy EI with plug-in incumbent). The objective's noise is measured by re-running the reference with tiny (1e-7)
perturbations of one flag (the pipeline is chaotic: any rounding change moves single flights).
Per-flight results are cached per configuration (cache/<model>/<key>.json), so a killed run loses nothing.
"""
import argparse, hashlib, json, math, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
UID = os.getuid()
FEEDS = Path(f'/tmp/learned-{UID}/feeds')
BIN = Path(f'/tmp/learned-{UID}/bin')
STATE = Path(os.environ.get('BO_STATE', '/var/tmp/realism-94445/bo'))
LOGS = HERE / 'logs'

REF_FLAGS = {
    'mini': '-DPIPE_LA=0 -DPIPE_FXP=1 -DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=5 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2 -DPIPE_BAL=1 -DPIPE_EFIX=1 -DPIPE_VALVE=1 -DPIPE_FX0=0 -DPIPE_MAX=5 -DPIPE_VMAX=6 -DDETECT_CELLS=10 -DPIPE_LAIMU=1 -DPIPE_VCAP=0.44e6 -DPIPE_FXM=1 -DCU_PH0=26265 -DCU_MID=25987 -DCU_PHL=2559 -DCU_TRACK=4061 -DCU_CELL=1474 -DCU_CFULL=11512 -DCU_SEARCH=58244 -DCU_LK=830 -DCU_LKE=1820 -DCU_TRI=527 -DCU_MSCAN=258 -DCU_F0=4337 -DCU_FM=583 -DCU_FE=811 -DCU_FE_ON',
    'fast': '-DDPF_SIG=2.0 -DMAX_DEPTH=150.0 -DDPF_ADAPT=10 -DDPF_ADAPT_HI=20.0 -DDPF_ADAPT_LO=2.2',   # vins_fast_s3
}
BUILD = {'mini': (HERE / 'mini' / 'build_host.sh', 'host_vbomini_'), 'fast': (HERE / 'build_host.sh', 'host_vbo_')}

# searched flags: (name, reference value per model, low, high); all searched on a log scale
PARAMS = [
    ('SIG_PX',       {'mini': 0.7,  'fast': 0.7},  0.45,   1.1),    # reprojection noise (px)
    ('HUBER',        {'mini': 1.0,  'fast': 1.0},  0.6,    2.5),    # Huber threshold (x SIG_PX)
    ('OUT_PX',       {'mini': 1.5,  'fast': 1.5},  1.0,    2.5),    # outlier kill: mean reprojection error (px)
    ('SIG_ACC',      {'mini': 0.28, 'fast': 0.28}, 0.12,   0.6),    # accelerometer white noise
    ('SIG_GYR',      {'mini': 0.07, 'fast': 0.07}, 0.03,   0.16),   # gyro white noise
    ('BIAS_FLOOR_G', {'mini': 2e-3, 'fast': 2e-3}, 5e-4,   8e-3),   # shared gyro-bias prior sigma floor
    ('BIAS_FLOOR_A', {'mini': 0.01, 'fast': 0.01}, 2.5e-3, 0.04),   # shared accel-bias prior sigma floor
    ('DPF_SIG',      {'mini': 2.0,  'fast': 2.0},  1.2,    3.2),    # log-depth prior sigma
    ('DPF_ADAPT',    {'mini': 5.0,  'fast': 10.0}, 2.0,    25.0),   # depth-prior centre averaging length (features)
    ('VP_K',         {'mini': 1.2,  'fast': 1.2},  0.6,    2.4),    # velocity prior sigma = VP_K x running RMS speed
]
D = len(PARAMS)
# per-model search bounds (fast: lower bounds of SIG_PX / HUBER / VP_K widened after the mini run ended at them)
BOUNDS = {'mini': {n: (lo, hi) for n, _, lo, hi in PARAMS},
          'fast': {**{n: (lo, hi) for n, _, lo, hi in PARAMS}, 'SIG_PX': (0.35, 1.1), 'HUBER': (0.4, 2.5), 'VP_K': (0.4, 2.4)}}
MODEL = 'mini'   # set by main()

KIND_W = {'room': 0.5, 'warehouse': 0.25, 'forest': 0.25}
DEV_SETS = ['s3-dev', 's3-warehouse-dev', 's3-forest-dev', 'agile-hard-dev', 'agile-xfast-dev', 'normal-dev',
            's4-warehouse', 's4-forest', 'rd-*']
TEST_SETS = ['s3-test', 's3-warehouse-test', 's3-forest-test', 'rt-*', 'agile-hard-test', 'agile-xfast-test', 'fresh-hard',
             'fresh-xfast', 'heldout', 'test2-hard', 'test2-xfast', 'euroc-mh']
EXTRA_FEEDS = {'s4-warehouse': Path('/var/tmp/realism-94445/s4/feeds/s4-warehouse'),
               's4-forest': Path('/var/tmp/realism-94445/s4/feeds/s4-forest')}
SET_SIZE = {'s4-warehouse': 8, 's4-forest': 8}   # partial sets (still being generated) are left out
FAIL_ATE = 50.0
OBJ_GROUPED = {'mini': False, 'fast': True}
Y_CAP = 0.3   # GP target: J capped at the reference + Y_CAP
WORKERS = int(os.environ.get('BO_WORKERS', '6'))


def kind_of(flight):
    s = flight.split('/')[0]
    if 'warehouse' in s:
        return 'warehouse'
    if 'forest' in s:
        return 'forest'
    if s.startswith('euroc'):
        return 'euroc'
    return 'room'


def flights_of(patterns):
    out = []
    for p in patterns:
        names = sorted(d.name for d in FEEDS.iterdir() if d.name.startswith(p[:-1])) if p.endswith('*') else [p]
        for s in names:
            d = FEEDS / s if (FEEDS / s).exists() else EXTRA_FEEDS.get(s)
            if d is None or not d.exists():
                continue
            fl = sorted(f for f in d.iterdir() if (f / 'frames.g8').exists() and (f / 'frames.g8').stat().st_size == 92160000)
            if s in SET_SIZE and len(fl) < SET_SIZE[s]:
                continue
            out += [(f'{s}/{f.name}', f) for f in fl]
    return out


# ---------------------------------------------------------------- configurations
def to_params(model, x):
    B = BOUNDS[model]
    return {n: math.exp(math.log(B[n][0]) + xi * (math.log(B[n][1]) - math.log(B[n][0]))) for (n, *_), xi in zip(PARAMS, x)}


def to_x(model, params):
    B = BOUNDS[model]
    return [(math.log(params[n]) - math.log(B[n][0])) / (math.log(B[n][1]) - math.log(B[n][0])) for n, *_ in PARAMS]


def ref_params(model):
    return {n: ref[model] for n, ref, _, _ in PARAMS}


def flags_of(model, params):
    """reference flags with the searched ones replaced (flags equal to the reference are left as in the reference)"""
    names = {n for n in params}
    base = [f for f in REF_FLAGS[model].split() if f.split('=')[0][2:] not in names]
    extra = []
    for n, ref, _, _ in PARAMS:
        if n in params and params[n] != ref[model]:
            extra.append(f'-D{n}={params[n]:.10g}')
        elif ('-D' + n + '=') in REF_FLAGS[model]:
            extra.append([f for f in REF_FLAGS[model].split() if f.startswith('-D' + n + '=')][0])
    return ' '.join(base + extra)


def key_of(flags):
    return hashlib.sha1(flags.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- evaluation (cached per configuration and flight)
def run_flight(binary, feed):
    if not (feed / 'frames.g8').exists():
        raise RuntimeError(f'feed missing: {feed}')   # feeds in /dev/shm vanish at session end: never cache that as a failure
    try:
        r = subprocess.run([str(binary), str(feed)], capture_output=True, text=True, timeout=900)
        parts = r.stdout.split()
        rmse, frames = float(parts[parts.index('rmse') + 1]), int(parts[parts.index('frames') + 1])
        if not math.isfinite(rmse) or frames < 1:
            return FAIL_ATE if (feed / 'frames.g8').exists() else None
        return rmse
    except Exception:
        return FAIL_ATE if (feed / 'frames.g8').exists() else None


def evaluate(model, flags, flights, label=''):
    key = key_of(flags)
    cfile = STATE / 'cache' / model / f'{key}.json'
    cfile.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cfile.read_text()) if cfile.exists() else {'flags': flags, 'res': {}}
    todo = [(n, f) for n, f in flights if n not in cache['res']]
    if todo:
        script, prefix = BUILD[model]
        name = f'bo{key}'
        binary = BIN / f'{prefix}{name}'
        r = subprocess.run(['bash', str(script), name] + flags.split(), capture_output=True, text=True)
        if r.returncode != 0 or not binary.exists():
            raise RuntimeError('build failed: ' + r.stderr[-2000:])
        t0 = time.time()
        with ThreadPoolExecutor(WORKERS) as pool:
            futs = {pool.submit(run_flight, binary, f): n for n, f in todo}
            done = 0
            for fu in futs:
                v = fu.result()
                if v is None:
                    raise RuntimeError('feed vanished during the run')
                cache['res'][futs[fu]] = v; done += 1
                if done % 40 == 0:
                    tmp = cfile.with_suffix('.tmp'); tmp.write_text(json.dumps(cache)); os.replace(tmp, cfile)
        tmp = cfile.with_suffix('.tmp'); tmp.write_text(json.dumps(cache)); os.replace(tmp, cfile)
        binary.unlink(missing_ok=True)
        print(f'  [{label}] {key}: {len(todo)} flights in {time.time() - t0:.0f} s', flush=True)
    return {n: cache['res'][n] for n, _ in flights}


def group_of(flight):
    s = flight.split('/')[0]
    return 'rd' if s.startswith(('rd-', 'rt-')) else ('s4' if s.startswith('s4-') else ('s3' if s.startswith('s3-') else 'other'))


def objective(res):
    """returns J (weighted mean log ATE), weighted mean ATE, per-kind mean ATE.
    mini: kind = mean over its flights. fast (OBJ_GROUPED): kind = mean over source groups (simulated s3 / big-scene s4 /
    realistic camera rd / stage-2 agile rooms), so the 64 realistic-camera flights (all speed tiers) count 1/3 per kind."""
    if OBJ_GROUPED.get(MODEL):
        sub = {}
        for n, v in res.items():
            sub.setdefault((kind_of(n), group_of(n)), []).append(math.log(max(v, 0.02)))
        subw = {}
        for n, v in res.items():
            subw.setdefault((kind_of(n), group_of(n)), []).append(v)
        ks = {k for k, _ in sub}
        J = sum(KIND_W.get(k, 0) * np.mean([np.mean(sub[g]) for g in sub if g[0] == k]) for k in ks) / sum(KIND_W.get(k, 0) for k in ks)
        W = sum(KIND_W.get(k, 0) * np.mean([np.mean(subw[g]) for g in subw if g[0] == k]) for k in ks) / sum(KIND_W.get(k, 0) for k in ks)
        return float(J), float(W), {f'{k}/{g}': float(np.mean(v)) for (k, g), v in subw.items()}
    by = {}
    for n, v in res.items():
        by.setdefault(kind_of(n), []).append(v)
    J = sum(KIND_W[k] * np.mean(np.log(np.maximum(by[k], 0.02))) for k in KIND_W if k in by) / sum(KIND_W[k] for k in KIND_W if k in by)
    W = sum(KIND_W[k] * np.mean(by[k]) for k in KIND_W if k in by) / sum(KIND_W[k] for k in KIND_W if k in by)
    return float(J), float(W), {k: float(np.mean(v)) for k, v in by.items()}


# ---------------------------------------------------------------- log
def log_path(model):
    return LOGS / f'{model}.jsonl'


def read_log(model):
    p = log_path(model)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def write_log(model, rows):
    p = log_path(model); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp'); tmp.write_text(''.join(json.dumps(r) + '\n' for r in rows)); os.replace(tmp, p)


def do_eval(model, params, kind, rows, flights):
    flags = flags_of(model, params)
    res = evaluate(model, flags, flights, label=f'{model} #{len(rows)} {kind}')
    J, W, kinds = objective(res)
    row = dict(i=len(rows), kind=kind, x=to_x(model, params), params=params, key=key_of(flags), flags=flags, J=J, W=W,
               kinds=kinds, n=len(res), t=time.strftime('%Y-%m-%d %H:%M:%S'))
    rows.append(row)
    with open(log_path(model), 'a') as fh:
        fh.write(json.dumps(row) + '\n')
    ref = rows[0]
    print(f'#{row["i"]:3d} {kind:7s} J {J:+.4f} (dJ {J - ref["J"]:+.4f})  W {W:.3f}  ' +
          ' '.join(f'{k[0]} {v:.3f}' for k, v in sorted(kinds.items())) + '  ' +
          ' '.join(f'{n}={params[n]:.3g}' for n, *_ in PARAMS), flush=True)
    return row


def backfill(model, rows, flights):
    """the dev set grew (a set finished generating): evaluate the missing flights of logged configurations"""
    names = {n for n, _ in flights}
    changed = False
    for r in rows:
        if r['n'] != len(names):
            res = evaluate(model, r['flags'], flights, label=f'backfill #{r["i"]}')
            r['J'], r['W'], r['kinds'] = objective(res); r['n'] = len(res); changed = True
    if changed:
        write_log(model, rows)


# ---------------------------------------------------------------- GP
def fit_gp(rows):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    X = np.array([r['x'] for r in rows]); y = np.array([r['J'] for r in rows])
    y = np.minimum(y, rows[0]['J'] + Y_CAP)   # blow-up configurations are capped (they would dominate the GP's scale)
    k = ConstantKernel(1.0, (1e-3, 1e2)) * Matern(length_scale=np.full(D, 0.5), length_scale_bounds=(0.05, 50.0), nu=2.5) \
        + WhiteKernel(0.1, (1e-5, 1.0))
    gp = GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=8, random_state=len(rows))
    gp.fit(X, y)
    return gp


def latent(gp, X):
    mu, sd = gp.predict(X, return_std=True)
    noise = gp.kernel_.k2.noise_level * gp._y_train_std ** 2
    return mu, np.sqrt(np.maximum(sd ** 2 - noise, 1e-12))


def propose(gp, rows, rng):
    from scipy.stats import norm, qmc
    X = np.array([r['x'] for r in rows])
    mu_obs, _ = latent(gp, X)
    best = mu_obs.min()
    cand = [qmc.Sobol(D, seed=int(rng.integers(1 << 30))).random(8192)]
    top = X[np.argsort(mu_obs)[:8]]
    for s in (0.03, 0.08, 0.15):
        cand.append(np.clip(np.repeat(top, 300, 0) + rng.normal(0, s, (len(top) * 300, D)), 0, 1))
    C = np.vstack(cand)
    mu, sd = latent(gp, C)
    z = (best - mu) / sd
    ei = (best - mu) * norm.cdf(z) + sd * norm.pdf(z)
    j = int(np.argmax(ei))
    return C[j], float(ei[j]), float(mu[j]), float(sd[j])


# ---------------------------------------------------------------- commands
def cmd_run(a):
    model = a.model
    flights = flights_of(DEV_SETS)
    rows = read_log(model)
    print(f'{model}: {len(flights)} dev flights, {len(rows)} logged evaluations', flush=True)
    backfill(model, rows, flights)
    rng = np.random.default_rng(1000 + len(rows))
    ref = ref_params(model)
    if not rows:
        do_eval(model, ref, 'ref', rows, flights)
    # noise: tiny perturbations of the reference (one flag at a time, x(1+1e-7))
    for n, *_ in PARAMS[:a.noise]:
        if sum(r['kind'] == 'noise' for r in rows) >= a.noise:
            break
        if any(r['kind'] == 'noise' and r.get('pert') == n for r in rows):
            continue
        p = dict(ref); p[n] = ref[n] * (1 + 1e-7)
        do_eval(model, p, 'noise', rows, flights); rows[-1]['pert'] = n; write_log(model, rows)
    from scipy.stats import qmc
    init = qmc.Sobol(D, seed=7).random(a.init)
    for k in range(sum(r['kind'] == 'init' for r in rows), a.init):
        do_eval(model, to_params(model, init[k]), 'init', rows, flights)
    while len(rows) < a.budget:
        gp = fit_gp(rows)
        if (len(rows) + 1) % 8 == 0:   # every 8th: exploit (argmin of the posterior mean near the best points)
            X = np.array([r['x'] for r in rows]); mu_obs, _ = latent(gp, X)
            top = X[np.argsort(mu_obs)[:8]]
            C = np.vstack([top, np.clip(np.repeat(top, 500, 0) + rng.normal(0, 0.05, (4000, D)), 0, 1)])
            mu, sd = latent(gp, C); x = C[int(np.argmin(mu))]; kind = 'exploit'
        else:
            x, ei, m, s = propose(gp, rows, rng); kind = 'bo'
        do_eval(model, to_params(model, x), kind, rows, flights)
    cmd_report(a)


def cmd_report(a):
    model = a.model
    rows = read_log(model)
    gp = fit_gp(rows)
    X = np.array([r['x'] for r in rows]); y = np.array([r['J'] for r in rows])
    mu, sd = latent(gp, X)
    ref = rows[0]
    nz = [r['J'] for r in rows if r['kind'] in ('ref', 'noise')]
    print(f'{model}: {len(rows)} evaluations, {rows[0]["n"]} dev flights')
    print(f'kernel: {gp.kernel_}')
    print(f'noise (ref + {len(nz) - 1} tiny perturbations): J sd {np.std(nz, ddof=1):.4f}, range {min(nz) - ref["J"]:+.4f}..{max(nz) - ref["J"]:+.4f}; '
          f'GP white-noise sd {math.sqrt(gp.kernel_.k2.noise_level) * gp._y_train_std:.4f}')
    print(f'ref: J {ref["J"]:.4f}  W {ref["W"]:.3f}  ' + ' '.join(f'{k} {v:.3f}' for k, v in sorted(ref['kinds'].items())))
    print(f'GP posterior mean at ref: {mu[0] - ref["J"]:+.4f} (sd {sd[0]:.4f})')
    print('best by posterior mean (dJ vs ref observation; exp(dJ)-1 = geometric-mean ATE change):')
    for j in np.argsort(mu)[:a.top]:
        r = rows[j]
        print(f'  #{r["i"]:3d} {r["kind"]:7s} post {mu[j] - ref["J"]:+.4f} (sd {sd[j]:.4f})  obs {r["J"] - ref["J"]:+.4f}  W {r["W"]:.3f} ({r["W"] - ref["W"]:+.3f})  ' +
              ' '.join(f'{n}={r["params"][n]:.3g}' for n, *_ in PARAMS))
    print('best observed:')
    for j in np.argsort(y)[:5]:
        r = rows[j]
        print(f'  #{r["i"]:3d} obs {r["J"] - ref["J"]:+.4f} post {mu[j] - ref["J"]:+.4f}  W {r["W"]:.3f}')
    ls = gp.kernel_.k1.k2.length_scale
    print('ARD length scales (unit cube; short = influential): ' + ' '.join(f'{n} {l:.2f}' for (n, *_), l in zip(PARAMS, ls)))


def cmd_eval(a):
    model = a.model
    sets = {'dev': DEV_SETS, 'test': TEST_SETS}.get(a.sets, a.sets.split(','))
    flights = flights_of(sets)
    flags = a.flags if a.flags else REF_FLAGS[model]
    res = evaluate(model, flags, flights, label=a.name)
    out = STATE / 'evals' / model / f'{a.name}__{a.sets.replace(",", "+")}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(name=a.name, flags=flags, key=key_of(flags), res=res)))
    J, W, kinds = objective(res)
    print(f'{a.name} [{model}] {len(res)} flights: J {J:.4f} W {W:.3f} ' + ' '.join(f'{k} {v:.3f}' for k, v in sorted(kinds.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', choices=['mini', 'fast'])
    ap.add_argument('cmd', choices=['run', 'report', 'eval'])
    ap.add_argument('--budget', type=int, default=100)
    ap.add_argument('--init', type=int, default=16)
    ap.add_argument('--noise', type=int, default=5)
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--flags', default='')
    ap.add_argument('--sets', default='test')
    ap.add_argument('--name', default='cand')
    a = ap.parse_args()
    global MODEL
    MODEL = a.model
    {'run': cmd_run, 'report': cmd_report, 'eval': cmd_eval}[a.cmd](a)


if __name__ == '__main__':
    main()
