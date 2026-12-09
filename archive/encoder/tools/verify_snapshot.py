"""CPU loader QA on train/val/heldout only; pin the publisher's immutable snapshot."""
from pathlib import Path
import sys,json,hashlib
E=Path('/var/tmp/realism-94445/enc');sys.path.insert(0,str(E/'lib'))
import numpy as np
assert tuple(int(x) for x in np.__version__.split('.')[:2])>=(2,3)
import torch
import dataset as D, shardio as S
marker=json.loads((E/'data/MAIN_READY.json').read_text());path=Path(marker['index_path'])
assert marker['family_audit_passed'] and marker['ready'] and not marker['errors']
assert hashlib.sha256(path.read_bytes()).hexdigest()==marker['index_sha256']
index=json.loads(path.read_text());rows=[]
for split in ('train','val','heldout'):
 for src in index['sources']:
  entries=[e for e in index['entries'] if e['split']==split and e['source']==src]
  if not entries:continue
  ds=D.EncDataset(str(path),split,sources=[src],gaps=(1,),aug='none',crop_scale=(1.,1.),grey_p=0)
  geo=[]
  for i in sorted({0,len(ds)//2,len(ds)-1}):
   b=ds[i];im=b['img0'].numpy();K=b['K'].numpy();T=b['T_1_0'].numpy();dep=b['depth'][0].numpy()
   assert im.shape==(3,240,320) and np.isfinite(im).all() and 0<=im.min()<=im.max()<=1
   assert np.isfinite(K).all() and (K[:,:2]>0).all()
   assert np.isfinite(T).all() and np.allclose(T[3],[0,0,0,1])
   assert np.allclose(T[:3,:3]@T[:3,:3].T,np.eye(3),atol=1e-4)
   assert np.isfinite(dep).all() and (dep>=0).all()
   if bool(b['avail'][D.AVAIL.index('flow')]):
    fl=b['flow'].numpy().transpose(1,2,0);st=b['fstat'].numpy();valid=st==0
    assert np.isfinite(fl).all()
    gf,_=S.flow_from_depth(dep,K[0],K[1],T)
    if valid.sum()>100:geo.append(float(np.median(np.linalg.norm(fl-gf,axis=-1)[valid])))
  if geo:assert max(geo)<0.05,(src,split,geo)
  rows.append(dict(source=src,split=split,clips=len(entries),samples_checked=min(3,len(ds)),flow_geo_median_px=geo))
out=dict(index_path=str(path),index_sha256=marker['index_sha256'],samples=sum(r['samples_checked'] for r in rows),groups=rows,passed=True)
(E/'logs/verify_main_snapshot_loader.json').write_text(json.dumps(out,indent=1))
print('PASS',out['samples'],'samples across',len(rows),'source/split groups; max flow/depth/pose disagreement',max((max(r['flow_geo_median_px']) for r in rows if r['flow_geo_median_px']),default=0))
