import sys,json,hashlib
from pathlib import Path
E=Path('/var/tmp/realism-94445/enc');sys.path.insert(0,str(E));sys.path.insert(0,str(E/'student'))
import train_student
train_student.install()
import torch
from lib.config import load_config
from lib.adapter import finalize_cfg
from lib.model import build_model
from lib.data_iface import make_loader,prepare

torch.set_num_threads(2)
cfg=finalize_cfg(load_config('/tmp/encoder-student-audit/configs/student-S0-main-v1.yaml',['data.workers=0','data.batch_size=4','data.real_frac=0','data.loader_aug=none','data.crop_scale=[1,1]']))
assert hashlib.sha256(Path(cfg.data.index).read_bytes()).hexdigest()==cfg.experiment.index_sha256
m=build_model(cfg).eval()
b=prepare(next(iter(make_loader(cfg,'train',True,device='cpu'))),cfg,'cpu',train=False)
with torch.no_grad():o=m(b['img1'],b['img2'],b['K'])
assert o['flow'].shape==(4,2,240,320)
assert torch.isfinite(o['depth_log']).all()
for file in Path('/tmp/encoder-student-audit/configs').glob('*.yaml'):
 c=finalize_cfg(load_config(file))
 assert c.data.index==cfg.data.index
 n=build_model(c)
 print(file.name,c.name,n.spec['name'],c.model.qat_start,c.train.total_steps)
print('PASS pinned main configs and real training loader batch; per-label masking available', {k:int(v.sum()) for k,v in b['avail'].items()})
