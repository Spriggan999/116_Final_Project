"""Upload the teacher-s-v3b final evaluation (approved payload: evaluation/probe metrics, val + held-out panels; no test data).
    $PY recovery/log_teacher_eval_v1.py [TAG]   (TAG of diag_/side_ outputs, default final)
"""
import os, sys, json, math
from pathlib import Path
E = Path('/var/tmp/realism-94445/enc')
sys.path.insert(0, str(E))
import lib  # noqa: F401
import wandb

TAG = sys.argv[1] if len(sys.argv) > 1 else 'final'
D = E / 'ckpt/teacher-s-v3b'
rep = json.loads((D / 'report_main.json').read_text())
assert rep.get('complete'), 'report_main.json incomplete'
fin = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
run = wandb.init(project='vio-encoder', group='teacher', name='teacher-s-v3b-eval', id='teacher-s-v3b-eval', resume='allow',
                 dir=os.environ['WANDB_DIR'], config={'checkpoint_step': rep['step'], 'index': rep['evaluation']['index'],
                 'max_batches': rep['evaluation']['max_batches'], 'probe_steps': rep['evaluation']['probe_steps'],
                 'train_run': 'teacher-s-v3b'})
m = {}
for sp in ('val', 'heldout'):
    m.update({f'eval/{sp}/{k}': v for k, v in rep.get(sp, {}).items() if fin(v)})
for enc, vals in rep.get('probes', {}).items():
    m.update({f'eval/probe/{enc}/{k}': v for k, v in vals.items() if fin(v)})
for sp, g in rep.get('baseline_flow', {}).items():
    for grp, vals in g.items():
        m.update({f'eval/baseline_flow/{sp}/{grp}/{k}': v for k, v in vals.items() if fin(v)})
m.update({f'eval/baseline_depth/{k}': v for k, v in rep.get('baseline_depth', {}).items() if fin(v)})
for feed, vals in rep.get('real', {}).items():
    seen = rep.get('real_split', {}).get(feed, '?')
    for gap, mm in vals.items():
        m.update({f'eval/real_{seen}/{feed}/{gap}/{k}': v for k, v in mm.items() if fin(v)})
dp = D / f'diag_{TAG}.json'
if dp.exists():
    dg = json.loads(dp.read_text())
    for g, o in dg['groups'].items():
        for k, v in o.items():
            if isinstance(v, dict):
                m.update({f'diag/{g}/{k}/{s}': x for s, x in v.items() if fin(x)})
run.log(m)
for sp, p in rep.get('panel_paths', {}).items():
    if sp in ('val', 'heldout') and os.path.exists(p):
        run.log({f'panel/{sp}': wandb.Image(p)})
st = D / f'side_{TAG}' / 'side_stats.txt'
if st.exists():
    run.summary['side_stats_depth_bias'] = st.read_text()[:4000]
run.summary['scope'] = ('Scene-disjoint val + whole-source held-out (TA House/Office/GreatMarsh/IndustrialHangar, warehouse6 x4, forest6 x4) of snapshot main-v2 b33b670b; '
                        'real feeds marked train were seen unlabelled (self-supervised) during training.')
print('synced', run.url)
run.finish()
