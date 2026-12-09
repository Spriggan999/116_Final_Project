"""Print the bar table of embed_eval.json results.  python temporal/table.py RESULT_DIR [REF_RESULT_DIR]"""
import json, math, sys

R = json.load(open(sys.argv[1] + '/embed_eval.json'))
REF = json.load(open(sys.argv[2] + '/embed_eval.json')) if len(sys.argv) > 2 else None
P = R['probes']
SETS = ['val/room', 'val/warehouse', 'val/forest', 'ho/room', 'ho/warehouse', 'ho/forest', 'real']
f = lambda x, d=2: '  -  ' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def best(o, metric, pre=('r', 'm', 'x', 'y')):
    v = [(o.get(f'{p}_{metric}'), p) for p in pre if o.get(f'{p}_{metric}') is not None and not math.isnan(o.get(f'{p}_{metric}'))]
    return min(v) if v else (None, '')


print('== PROBES (clean), median errors; best of ridge(r)/MLP(m) on global emb., ridge(x)/MLP(y) on cell-correlation pair emb.')
print(f"{'set':14s} | {'vdir deg  model/rand/const/head':34s} | {'ln speed':26s} | {'rot deg':26s} | {'grav deg':26s} | "
      f"{'depth |bias| lin/mlp/rand/head':32s} | {'match px m/r/zero':18s}")
for s in SETS:
    o, r = P['model|clean'].get(s, {}), P['random|clean'].get(s, {})
    if not o:
        continue
    row = [f'{s:14s}']
    for m in ('dir', 'sp', 'rot'):
        b, p = best(o, m); br, _ = best(r, m)
        row.append(f"{f(b, 1 if m != 'sp' else 2)}{p} {f(br, 1 if m != 'sp' else 2)} {f(o.get('c_' + m), 1 if m != 'sp' else 2)} {f(o.get('h_' + m), 1 if m != 'sp' else 2)}".ljust(26 if m != 'dir' else 34))
    b, p = best(o, 'grav', ('r', 'm')); br, _ = best(r, 'grav', ('r', 'm'))
    row.append(f"{f(b, 1)}{p} {f(br, 1)} {f(o.get('c_grav'), 1)} {f(o.get('h_grav'), 1)}".ljust(26))
    row.append(f"{f(o.get('r_dep_absbias'))} {f(o.get('m_dep_absbias'))} {f(min(r.get('r_dep_absbias', 9), r.get('m_dep_absbias', 9)))} {f(o.get('h_dep_absbias'))}".ljust(32))
    row.append(f"{f(o.get('match'), 1)} {f(r.get('match'), 1)} {f(o.get('match_zero'), 1)}")
    print(' | '.join(row))

print('\n== ROBUSTNESS (model, relative change of the best clean probe vs clean, pooled val / ho / real)')
keys = [('dir', 'vdir'), ('sp', 'lnsp'), ('rot', 'rot'), ('grav', 'grav')]
conds = ['blur25', 'blur50', 'exp0.5', 'exp2', 'noise', 'fov1.3']
print(f"{'group':6s} {'metric':10s} " + ' '.join(f'{c:>8s}' for c in conds))
for g in ('val', 'ho', 'real'):
    o0 = P['model|clean'].get(g, {})
    for m, nm in keys + [('dep', 'depth|b|'), ('match', 'match'), ('h_dir', 'head vdir'), ('h_dep', 'head |b|')]:
        if m == 'dep':
            k = 'm_dep_absbias'
        elif m == 'match':
            k = 'match'
        elif m == 'h_dir':
            k = 'h_dir'
        elif m == 'h_dep':
            k = 'h_dep_absbias'
        else:
            _, p = best(o0, m, ('r', 'm', 'x', 'y') if m != 'grav' else ('r', 'm'))
            k = f'{p}_{m}'
        v0 = o0.get(k)
        if v0 is None or math.isnan(v0):
            continue
        cells = []
        for c in conds:
            v = P.get(f'model|{c}', {}).get(g, {}).get(k)
            cells.append(f'{(v / v0 - 1) * 100:+7.0f}%' if v is not None and not math.isnan(v) else '      - ')
        print(f'{g:6s} {nm:10s} ' + ' '.join(cells) + f'   (clean {v0:.3g}, {k})')

print('\n== CALIBRATION (err/expected, log-corr) clean')
for g in ('val', 'ho', 'real'):
    o = P['model|clean'].get(g, {})
    print(f'{g:5s} ' + '  '.join(f"{k[4:]} {f(v[0])}/{f(v[1])}" for k, v in o.items() if k.startswith('cal_')))

if 'feeds' in R:
    print('\n== FEEDS: depth at tracked corners (side_gt) per set: |bias| mean, bias sd, 1s-avg drift sd, frame sd, spread | calib raw ratio/debiased ratio/logcorr(debiased)/cov1sig')
    for en in R['feeds']:
        for s, o in R['feeds'][en].items():
            for k in ('h_dep', 'm_dep', 'r_dep'):
                x = o.get(k)
                if not x:
                    continue
                cal = f"| {f(x.get('cal_ratio'))} {f(x.get('cal_ratio_debiased'))} {f(x.get('cal_logcorr_debiased'))} {f(x.get('cov_1sig'))}" if x.get('cal_ratio') == x.get('cal_ratio') and 'cal_ratio' in x else ''
                print(f"{en:7s} {s:17s} {k:6s} n{x['flights']:3d}  |b| {f(x['abs_bias'], 3)}  sd {f(x['bias_sd'], 3)}  mean {x['bias_mean']:+.3f}  "
                      f"1s {f(x['avg1s_sd'], 3)}  fr {f(x['frame_sd'], 3)}  spread {f(x['spread'], 3)} {cal}"
                      + (f" | rel sd {f(x.get('rel_sd'), 3)} d1s {f(x.get('rel_d1s'), 3)} calrel {f(x.get('cal_ratio_rel'))} cov2 {f(x.get('cov_2sig'))}" if 'rel_sd' in x else ''))
            j = o.get('jitter')
            if j:
                print(f"{en:7s} {s:17s} jitter: static pairs {j['n_static']}, g static/move4 {f(j['ratio_static_move4'], 3)}, "
                      f"depth static sd {f(j['d_static_sd'], 4)} (all {f(j['d_all1_sd'], 4)})")
if 'feeds' in R and any('cov' in o for en in R['feeds'] for o in R['feeds'][en].values()):
    print('\n== STRUCTURED DEPTH COVARIANCE at tracked corners (Gaussian ideals: z rms 1, cov1 .683, cov2 .954)')
    print('relative (frame-median removed): z rms / cov1 / cov2 / logcorr | scale: sig_s mean, per-frame err rms, z rms, cov1, flight-bias z rms |'
          ' marginal abs cov1/cov2 struct vs diag-ablation | NLL/pt struct, diag, rel-only | maha struct/diag')
    for en in R['feeds']:
        for s_, o in R['feeds'][en].items():
            c = o.get('cov')
            if not c:
                continue
            print(f"{en:7s} {s_:17s} n{c['flights']:3d} rel {f(c['rel_zrms'])} {f(c['rel_cov1'])} {f(c['rel_cov2'])} {f(c['rel_err_sig_logcorr'])} | "
                  f"s {f(c['scale_sig'], 3)} err {f(c['scale_err_rms'], 3)} z {f(c['scale_zrms'])} c1 {f(c['scale_cov1'])} fz {f(c['flight_bias_zrms'])} | "
                  f"abs {f(c['abs_cov1'])}/{f(c['abs_cov2'])} diag {f(c['abs_cov1_diag'])}/{f(c['abs_cov2_diag'])} | "
                  f"nll {f(c['nll_struct'])} {f(c['nll_diag'])} {f(c['nll_relonly'])} | maha {f(c['maha_struct'])} {f(c['maha_diag'])}")
print('\n== COLLAPSE')
for k, v in R['collapse'].items():
    print(f"{k:16s} dims {v['dims']} erank {v['erank']:.1f} ({v['erank_frac'] * 100:.1f} %) dead {v['dead_frac']:.3f}")
