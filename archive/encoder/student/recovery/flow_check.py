import sys, json, math, time
from pathlib import Path
E=Path('/var/tmp/realism-94445/enc'); sys.path.insert(0,str(E)); sys.path.insert(0,str(E/'student'))
import lib
import torch
from lib.config import load_config
from models import build_student

torch.set_num_threads(2)
torch.manual_seed(231)
res={}
for label, qat in [('float',-1),('qat',0)]:
 cfg=load_config(None,['model.student=S0','model.chans=g',f'model.qat_start={qat}','data.n_sem=21'])
 m=build_student(cfg).train()
 a=torch.rand(2,3,240,320); b=torch.roll(a, shifts=(1,2), dims=(2,3)); K=torch.tensor([[100.,100.,159.5,119.5]]*2)
 target=torch.tensor([2.,1.]).view(1,2,1,1)
 opt=torch.optim.Adam(m.parameters(),lr=.005)
 losses=[]
 for i in range(60):
  o=m(a,b,K); loss=(o['flow']-target).square().mean(); opt.zero_grad(); loss.backward()
  if i==0:
   grad={n:float(p.grad.abs().sum()) if p.grad is not None else None for n,p in m.named_parameters() if n.startswith('layers.')}
  opt.step(); losses.append(float(loss.detach()))
 res[label]={'initial_mse':losses[0],'final_mse':losses[-1],'min_mse':min(losses),'gradients_first_step':grad}
 assert all(math.isfinite(x) for x in losses)
 assert losses[-1]<losses[0]*.1,(label,losses)
 assert grad['layers.head.weight']>0 and next(v for k,v in grad.items() if k.endswith('.weight'))>0,grad
print(json.dumps(res,indent=2))
