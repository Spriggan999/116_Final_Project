"""Publish the explicitly approved local teacher evaluation diagnostics."""
import os,sys,json,math
from pathlib import Path
E=Path('/var/tmp/realism-94445/enc')
sys.path.insert(0,str(E))
import lib
import wandb
report=json.loads((E/'ckpt/teacher-s-v0/report.json').read_text())
run=wandb.init(project='vio-encoder',group='teacher',name='teacher-s-v0-eval',id='teacher-s-v0-eval',resume='allow',
    config={'checkpoint_step':report['step'],'dataset':'smoke','scope':'same-scene plumbing and real dev validation','probe_steps':400,'batch_size':16},dir=os.environ['WANDB_DIR'])
metrics={f'eval/val/{k}':v for k,v in report['val'].items() if isinstance(v,(int,float)) and math.isfinite(v)}
for encoder,vals in report['probes'].items():
    metrics.update({f'eval/probe/{encoder}/{k}':v for k,v in vals.items() if isinstance(v,(int,float)) and math.isfinite(v)})
for feed,vals in report['real'].items():
    if report.get('real_split',{}).get(feed)!='val':continue
    for gap,m in vals.items():
        metrics.update({f'eval/real_val/{feed}/{gap}/{k}':v for k,v in m.items() if isinstance(v,(int,float)) and math.isfinite(v)})
run.log(metrics)
keys=sorted(report['probes']['trained'])
run.log({'frozen_encoder_probes':wandb.Table(columns=['encoder']+keys,data=[[name]+[report['probes'][name][k] for k in keys] for name in ('trained','random')])})
run.summary['scope']='Smoke scenes overlap training; real headline uses held-out dev trajectories only. No downstream ATE claim.'
url=run.url
run.finish()
print('Teacher evaluation synced:',url)
