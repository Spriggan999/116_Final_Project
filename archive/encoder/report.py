"""Tables from eval.py report.json files. Owner: encteacher.
    python report.py ckpt/teacher-s-v1/report.json [ckpt/teacher-m-v1/report.json ...] [--split val] [--out tables.md]
Prints, per report: metrics per group (domains, held-out sources) for RGB and grey input, probes, baselines, real feeds;
and a ladder table (one row per report) when several are given."""
import argparse, json, sys

METRICS = [('flow_epe_valid', 'flow EPE valid', 2), ('flow_epe_all', 'EPE all', 2), ('flow_epe_zero', 'zero-flow', 2), ('validity_acc', 'valid acc', 3),
           ('depth_absrel_rel', 'AbsRel rel', 3), ('depth_d1_rel', 'd1 rel', 3), ('depth_absrel_metric', 'AbsRel metric', 3), ('depth_d1_metric', 'd1 metric', 3),
           ('depth_absrel_flat', 'AbsRel flat', 3), ('normal_mean_deg', 'normal mean', 1), ('normal_median_deg', 'normal med', 1),
           ('pose_rot_deg', 'rot deg', 3), ('pose_rot_deg_identity', 'rot ident', 3), ('pose_dir_deg', 'dir deg', 1),
           ('sem_miou', 'mIoU', 3), ('inst_group_iou', 'inst IoU', 3), ('inst_center_f1', 'inst F1', 3), ('gravity_deg', 'grav deg', 2), ('n_samples', 'n', 0)]
LADDER = ['flow_epe_valid', 'validity_acc', 'depth_absrel_rel', 'depth_absrel_metric', 'normal_mean_deg', 'pose_rot_deg', 'pose_dir_deg', 'sem_miou', 'inst_group_iou']


def groups(res, colour):
    g = []
    for k in res:
        p = k.split('/')
        if len(p) == 3 and p[0] == colour and p[1] not in ('calib', 'collapse', 'class') and p[1] not in g:
            g.append(p[1])
    order = lambda x: (0 if x == 'all' else 1 if not x.startswith(('heldout', 'src-')) else 2 if x.startswith('heldout') else 3, x)
    return sorted(g, key=order)


def table(res, colour, out):
    gs = groups(res, colour)
    out.append('| group | ' + ' | '.join(m[1] for m in METRICS) + ' |')
    out.append('|' + '---|' * (len(METRICS) + 1))
    for g in gs:
        row = []
        for key, _, nd in METRICS:
            v = res.get(f'{colour}/{g}/{key}')
            row.append('-' if v is None else f'{v:.{nd}f}')
        out.append(f'| {g} | ' + ' | '.join(row) + ' |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('reports', nargs='+')
    ap.add_argument('--split', default='val')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    out, reps = [], []
    for p in a.reports:
        r = json.load(open(p))
        reps.append(r)
        out.append(f"## {r.get('name')}  (step {r.get('step')}, params {r['params']['total'] / 1e6:.2f} M, encoder {r['params']['encoder'] / 1e6:.2f} M)")
        for sp in [s for s in (a.split.split(',')) if s in r]:
            for colour in ('rgb', 'grey'):
                out.append(f'\n### split {sp}, {colour} input')
                table(r[sp], colour, out)
            res = r[sp]
            out.append('\ncalibration (rgb): ' + ', '.join(f'{k.split("/")[-1]} {v:.3f}' for k, v in res.items() if k.startswith('rgb/calib') and not k.endswith('bins')))
            out.append('collapse (rgb): ' + ', '.join(f'{k.split("/")[-1]} {v:.2f}' for k, v in res.items() if k.startswith('rgb/collapse') and ('erank' in k and 'frac' not in k or 'dead' in k or 'std_min' in k)))
            cls = {k.split('_')[-1]: v for k, v in res.items() if k.startswith('rgb/class/sem_iou')}
            if cls:
                out.append('class IoU (rgb): ' + ', '.join(f'{k}:{v:.2f}' for k, v in sorted(cls.items())))
        if 'probes' in r:
            out.append('\n### linear probes (frozen encoder) vs random encoder of the same size')
            ks = sorted(r['probes']['trained'])
            out.append('| encoder | ' + ' | '.join(ks) + ' |'); out.append('|' + '---|' * (len(ks) + 1))
            for nm in ('trained', 'random'):
                out.append(f'| {nm} | ' + ' | '.join(f"{r['probes'][nm].get(k, float('nan')):.3f}" for k in ks) + ' |')
        if 'baseline_flow' in r:
            out.append('\nclassical flow baselines: ' + json.dumps(r['baseline_flow']))
        if 'baseline_depth' in r:
            out.append('mean-depth baseline: ' + json.dumps(r['baseline_depth']))
        if 'real' in r:
            out.append('\n### real feeds (dev): flow vs KLT tracks, pose vs ground truth')
            cols = ['epe_vs_klt', 'epe_median', 'zero_flow_epe', 'inlier_1px', 'inlier_3px', 'sigma_logcorr', 'pred_valid_at_tracks', 'pose_rot_deg', 'pose_rot_deg_identity', 'pose_dir_deg', 'pose_dir_deg_median', 'pose_logscale_abs']
            out.append('| feed | gap | ' + ' | '.join(cols) + ' |'); out.append('|' + '---|' * (len(cols) + 2))
            for f, d in r['real'].items():
                for g, m in d.items():
                    f_ = f + ' (' + r.get('real_split', {}).get(f, '?') + ')'
                    out.append(f'| {f_} | {g} | ' + ' | '.join(f"{m.get(c, float('nan')):.3f}" for c in cols) + ' |')
        out.append('')
    if len(reps) > 1:
        out.append('## ladder (rgb, group all)')
        for sp in a.split.split(','):
            out.append(f'\nsplit {sp}')
            out.append('| model | params M | ' + ' | '.join(LADDER) + ' |'); out.append('|' + '---|' * (len(LADDER) + 2))
            for r in reps:
                if sp in r:
                    out.append(f"| {r.get('name')} | {r['params']['total'] / 1e6:.1f} | " + ' | '.join(f"{r[sp].get('rgb/all/' + k, float('nan')):.3f}" for k in LADDER) + ' |')
    txt = '\n'.join(out)
    print(txt)
    if a.out:
        open(a.out, 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
