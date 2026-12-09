import sys,json
from pathlib import Path
E=Path('/var/tmp/realism-94445/enc');sys.path.insert(0,str(E));sys.path.insert(0,str(E/'student'))
import train_student
train_student.install()
import torch
from eval import load_model,evaluate

torch.set_num_threads(2)
m,cfg,ck=load_model(E/'student/recovery/student-S0-v0r-audit.pt',device='cpu')
cfg.data.workers=0;cfg.data.batch_size=8
r={'checkpoint_step':ck['step'],'name':cfg.name,'dataset':cfg.data.index,'note':'Smoke plumbing only; pre-QAT checkpoint. Two batches, RGB input. Not a generalisation or ATE result.'}
for mode in ('float','integer'):
 m.int_mode=mode=='integer'
 v,_=evaluate(m,'val',cfg,max_batches=2,colours=('rgb',),device='cpu')
 r[mode]={k:v for k,v in v.items() if '/all/' in k or '/collapse/' in k}
print(json.dumps(r,indent=2))
