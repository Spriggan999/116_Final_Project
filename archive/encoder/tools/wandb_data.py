"""enc/tools/wandb_data.py (encdata): logs the data report of an index to W&B (project vio-encoder, group data).
  python wandb_data.py INDEX [--name data-main-v1] [--panels 2] [--offline]
Tables: clips / pairs per domain, source and split; unified-class pixel share per domain and per source; motion (median gap-1
flow, px at 320x240) and texture buckets; per-domain and per-source channel statistics (RMS contrast and Shi-Tomasi corner strength
of R, G, B); sample panels per source. Online when the W&B login works (wandb.Api().viewer), else offline. Nothing private is logged."""
import sys, json, argparse, os
import numpy as np
assert np.__version__ >= '2.3'
sys.path[:0] = ['/var/tmp/realism-94445/enc/lib', '/var/tmp/realism-94445/enc/tools']
ap = argparse.ArgumentParser(); ap.add_argument('index'); ap.add_argument('--name', default=''); ap.add_argument('--panels', type=int, default=2)
ap.add_argument('--offline', action='store_true'); ap.add_argument('--notes', default='')
a = ap.parse_args()
import wandb
online = not a.offline
if online:
    try:
        wandb.Api(timeout=20).viewer
    except Exception:  # noqa: BLE001
        online = False
if not online:
    os.environ['WANDB_MODE'] = 'offline'
J = json.load(open(f'/var/tmp/realism-94445/enc/data/index/{a.index}.json')); E = J['entries']; CT = J['class_table']
classes = CT['classes']
GAPS = (1, 2, 4)
pairs = lambda e: sum(max(0, e['n'] - g) for g in GAPS if not e.get('gaps') or g in e['gaps'])
run = wandb.init(project='vio-encoder', group='data', job_type='data', name=a.name or f'data-{a.index}', notes=a.notes,
                 config=dict(index=a.index, clips=len(E), pairs=sum(pairs(e) for e in E), sources=J['sources'], gaps=list(GAPS), stored_size=[320, 240]))
# ---- counts
t = wandb.Table(columns=['domain', 'source', 'split', 'clips', 'pairs_gap124', 'scenes', 'flights', 'labels'])
keys = sorted({(e['domain'], e['source'], e['split']) for e in E})
for d, s, sp in keys:
    ent = [e for e in E if (e['domain'], e['source'], e['split']) == (d, s, sp)]
    lab = ','.join(k for k, v in ent[0]['avail'].items() if v)
    t.add_data(d, s, sp, len(ent), sum(pairs(e) for e in ent), len({e['scene'] for e in ent}), len({e['flight'] for e in ent}), lab)
run.log({'counts': t})
t = wandb.Table(columns=['domain', 'train_clips', 'val_clips', 'test_clips', 'heldout_clips', 'train_pairs', 'sources'])
for d in sorted({e['domain'] for e in E}):
    ent = [e for e in E if e['domain'] == d]; c = lambda sp: sum(e['split'] == sp for e in ent)
    t.add_data(d, c('train'), c('val'), c('test'), c('heldout'), sum(pairs(e) for e in ent if e['split'] == 'train'), ' '.join(sorted({e['source'] for e in ent})))
    run.summary[f'clips/{d}'] = len(ent); run.summary[f'pairs/{d}'] = sum(pairs(e) for e in ent)
run.log({'counts_by_domain': t})
# ---- class pixel share
t = wandb.Table(columns=['group'] + classes)
groups = [('domain:' + d, [e for e in E if e['domain'] == d]) for d in sorted({e['domain'] for e in E})] + [('source:' + s, [e for e in E if e['source'] == s]) for s in J['sources']]
for name, ent in groups:
    sem = np.array([e['stats']['sem'] for e in ent if 'sem' in e['stats']])
    if len(sem):
        t.add_data(name, *[round(float(v) * 100, 2) for v in sem.mean(0)])
run.log({'class_pixel_share_percent': t})
# ---- motion and texture buckets
mb = [0, 1, 2, 4, 8, 16, 1e9]; tb = [0, 5, 10, 20, 40, 1e9]
t = wandb.Table(columns=['group', 'flow<1', '1-2', '2-4', '4-8', '8-16', '>16', 'median_px', 'tex<5', '5-10', '10-20', '20-40', '>40', 'median_tex', 'median_depth_m'])
for name, ent in groups:
    fm = np.array([e['stats'].get('flow_med', np.nan) for e in ent], float); tx = np.array([e['stats'].get('tex', np.nan) for e in ent], float)
    dm = np.array([e['stats'].get('depth_med', np.nan) for e in ent], float)
    hf = np.histogram(fm[np.isfinite(fm)], mb)[0] / max(1, np.isfinite(fm).sum()); ht = np.histogram(tx[np.isfinite(tx)], tb)[0] / max(1, np.isfinite(tx).sum())
    med = lambda x: round(float(np.nanmedian(x)), 2) if np.isfinite(x).any() else None
    t.add_data(name, *[round(float(v) * 100, 1) for v in hf], med(fm), *[round(float(v) * 100, 1) for v in ht], med(tx), med(dm))
run.log({'motion_texture_buckets_percent': t})
# ---- channel statistics
t = wandb.Table(columns=['group', 'clips', 'contrast_R', 'contrast_G', 'contrast_B', 'corner_R', 'corner_G', 'corner_B', 'corner_G_over_R', 'corner_G_over_B', 'mean_G'])
for name, ent in groups:
    c = np.array([e['stats']['contrast'] for e in ent if 'contrast' in e['stats']]); k = np.array([e['stats']['corner'] for e in ent if 'corner' in e['stats']])
    if len(c):
        cm, km = c.mean(0), k.mean(0)
        t.add_data(name, len(c), *[round(float(v), 2) for v in cm], *[round(float(v), 1) for v in km], round(float(km[1] / km[0]), 3), round(float(km[1] / km[2]), 3),
                   round(float(np.mean([e['stats']['mean'] for e in ent])), 1))
        if name.startswith('domain:'):
            for i, ch in enumerate('RGB'):
                run.summary[f'contrast_{ch}/{name[7:]}'] = float(cm[i]); run.summary[f'corner_{ch}/{name[7:]}'] = float(km[i])
run.log({'channel_statistics': t})
# ---- sample panels
if a.panels:
    import panel as P
    for s in J['sources']:
        for split in ('train', 'heldout'):
            try:
                img = P.make_panel(a.index, split=split, rows_per_source=a.panels, sources=[s], seed=3)
                run.log({f'panel/{s}': wandb.Image(img, caption=f'{s} ({split}): img0 | img1 | flow | status | 1/depth | normals | semantic | instance')}); break
            except Exception as ex:  # noqa: BLE001
                err = ex
        else:
            print('no panel for', s, type(err).__name__, err)
print('run', run.name, 'mode', 'online' if online else 'offline')
run.finish()
