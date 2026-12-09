"""Aggregate realstats JSONs into a sim-vs-real table and rank the gaps.
    python rstable.py [--groups default] [--split dev|test|all] [--metrics ...] [--md OUT.md]
Gap of a metric for a sim group = (median_sim - median_real) / spread_real, in log units for positive-scale metrics,
where spread_real = max(std over the real episodes in log units, 0.15) (a floor so tiny real spreads do not explode).
"""
import json, sys, re, argparse
from pathlib import Path
import numpy as np

ST = Path('/var/tmp/realism-94445/real3/stats')
# metric: (log-scale?, label)
METRICS = {
    'lapvar': (1, 'Laplacian var (native)'), 'lapvar_a': (1, 'Laplacian var (angular)'),
    'rms_contrast': (1, 'RMS contrast'), 'rms_contrast_a': (1, 'RMS contrast (angular)'),
    'lap_rel_a': (1, 'Lap var / pixel var (angular)'),
    'grad_gt10': (1, 'frac grad>10'), 'grad_gt10_a': (1, 'frac grad>10 (angular)'), 'grad_p90_a': (1, 'grad p90 (angular)'),
    'corner50': (1, 'rank-50 corner strength'), 'corner50_a': (1, 'rank-50 corner (angular)'), 'corners_1e3': (1, 'corners>1e3 /10k px'),
    'noise_sigma': (1, 'pixel noise sigma'),
    'bright_mean': (1, 'brightness mean'), 'bright_std_t': (1, 'brightness std over time'), 'dark_frac': (0, 'frac frames mean<40'),
    'clip_hi': (0, 'frac pixels >=250'),
    'jumps8_per_min': (0, 'exposure jumps >8 /min'), 'dmean_p99': (1, 'd-mean p99'),
    'repeats_per_min': (0, 'repeated frames /min'),
    'klt_surv_10': (0, 'KLT survival 0.5 s'), 'klt_surv_20': (0, 'KLT survival 1 s'), 'flow_rad_med': (1, 'flow rad/frame'),
    'invdepth_med': (1, 'parallax/m (inv depth)'),
    'blur_ratio': (1, 'sharpness fast/slow rotation'),
    'speed_mean': (1, 'speed m/s'), 'gyro_norm_mean': (1, 'omega mean'), 'vel_axis_angle_med': (0, 'vel-optical axis angle'),
    'acc_rms_lo': (1, 'acc RMS 0.2-5 Hz'), 'acc_rms_mid': (1, 'acc RMS 5-20 Hz'), 'gyro_rms_lo': (1, 'gyro RMS 0.2-5 Hz'),
    'acc_rms_hi': (1, 'acc RMS >20 Hz'), 'acc_peakiness': (1, 'acc >20 Hz peakiness'), 'gyro_rms_hi': (1, 'gyro RMS >20 Hz'),
    'gyro_diff_sigma': (1, 'gyro sample noise'), 'acc_diff_sigma': (1, 'acc sample noise'),
    'td_ms': (0, 'cam-IMU lag ms'), 'td_r2': (0, 'gyro-vs-image R^2'),
    'hfov': (0, 'hfov deg'),
}


def load_all():
    rows = []
    for f in ST.glob('*.json'):
        try: rows.append(json.loads(f.read_text()))
        except Exception: pass
    return rows


def kind(r):
    n, s = r['name'], r['set']
    if n.startswith('m3ed-forest'): return 'forest'
    if n.startswith('m3ed-indoor') or n.startswith('euroc-V'): return 'indoor'
    if n.startswith('euroc-MH'): return 'hall'
    if n.startswith('uzh'): return 'uzh'
    if 'forest' in n: return 'forest'
    if 'warehouse' in n: return 'warehouse'
    if 'ProcTHOR' in n: return 'room'
    return 'other'


def group_of(r):
    s, n, k = r['set'], r['name'], kind(r)
    if s.startswith('real-m3ed') or s.startswith('real-euroc'):
        return f'REAL-{k}-{"dev" if s.endswith("dev") else "test"}'
    if s == 'euroc-mh':
        return 'REAL-hall-' + ('dev' if re.search(r'MH_0[123]', n) else 'test')
    if s.startswith('real-uzh'): return 'REAL-uzh'
    m = re.match(r'(v\d+[a-z]*)-', s)
    if m: return f'{m.group(1)}-{k}' + ('-test' if s.endswith('test') else '')
    if s.startswith('s3-'): return f's3-{k}' + ('-test' if 'test' in s else '')
    if s.startswith('yaw'): return f'yaw-{k}' + ('-test' if 'test' in s else '')
    if s.startswith('s4-'): return f's4-{k}'
    if s.startswith('rd-'): return f'rd-{k}'
    if s.startswith('rt-'): return f'rd-{k}-test'
    return f'{s}-{k}'


def med(rows, m):
    v = np.array([r.get(m, np.nan) for r in rows], float); v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) else np.nan


def logspread(rows, m, lg):
    v = np.array([r.get(m, np.nan) for r in rows], float); v = v[np.isfinite(v)]
    if lg: v = np.log(np.maximum(v, 1e-9))
    return float(np.std(v)) if len(v) > 1 else np.nan


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--real', default='REAL-forest-dev,REAL-indoor-dev,REAL-hall-dev')
    ap.add_argument('--sims', default=''); ap.add_argument('--metrics', default=','.join(METRICS)); ap.add_argument('--rank', default='')
    ap.add_argument('--md'); a = ap.parse_args()
    rows = load_all()
    G = {}
    for r in rows: G.setdefault(group_of(r), []).append(r)
    reals = a.real.split(','); sims = a.sims.split(',') if a.sims else sorted(g for g in G if not g.startswith('REAL'))
    cols = [g for g in reals + sims if g in G] + sorted(g for g in G if g.startswith('REAL') and g not in reals)
    mets = a.metrics.split(',')
    lines = ['| metric | ' + ' | '.join(f'{c} ({len(G[c])})' for c in cols) + ' |', '|---' * (len(cols) + 1) + '|']
    for m in mets:
        lines.append(f'| {METRICS.get(m, (0, m))[1]} | ' + ' | '.join(f'{med(G[c], m):.3g}' for c in cols) + ' |')
    out = '\n'.join(lines)
    print(out)
    # gap ranking: each sim group vs a real reference group (pairs given as sim:real in --rank)
    if a.rank:
        for pair in a.rank.split(','):
            sg, rg = pair.split(':')
            rr = [x for g in rg.split('+') for x in G.get(g, [])]; ss = [x for g in sg.split('+') for x in G.get(g, [])]
            if not rr or not ss: continue
            gaps = []
            for m in mets:
                lg = METRICS.get(m, (0, m))[0]; a_, b_ = med(ss, m), med(rr, m)
                if not (np.isfinite(a_) and np.isfinite(b_)): continue
                sp = logspread(rr, m, lg)
                if lg: d = (np.log(max(a_, 1e-9)) - np.log(max(b_, 1e-9))); sp = max(sp if np.isfinite(sp) else 0, 0.15)
                else: d = a_ - b_; sp = max(sp if np.isfinite(sp) else 0, 0.15 * max(abs(b_), 0.05))
                gaps.append((abs(d) / sp, m, a_, b_, d, lg))
            gaps.sort(reverse=True)
            print(f'\n### gaps {sg} ({len(ss)}) vs {rg} ({len(rr)})')
            for z, m, x, y, d, lg in gaps:
                print(f'  {z:6.1f}  {METRICS.get(m, (0, m))[1]:32s} sim {x:9.4g}  real {y:9.4g}  ' + (f'ratio {np.exp(d):.2f}' if lg else f'diff {d:+.3g}'))
    if a.md: Path(a.md).write_text(out + '\n')
