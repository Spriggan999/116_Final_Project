import sys, time, json; sys.path.insert(0,'/home/cc/eecs116/fa26/class/eecs116-aaq/Documents/project_3/viobench/viobench/solution/examples/python/5_novel_approaches/worldmodel/tools')
import wm, torch, numpy as np
steps=int(sys.argv[1]); out=sys.argv[2]
eps=wm.load_buffer(['/var/tmp/realism-94445/wm/data/it0_zero','/var/tmp/realism-94445/wm/data/lin_it0_clean'])
tr=[e for e in eps if not wm.is_heldout(e['name'])]; va=[e for e in eps if wm.is_heldout(e['name'])]
B, Bv = wm.Batcher(tr), wm.Batcher(va)
t=time.time(); ens=wm.train_model(B,Bv,steps=steps,members=3); print('time',time.time()-t)
torch.save(ens.state_dict(),out)
print(json.dumps(wm.model_accuracy(ens,Bv),indent=0))
