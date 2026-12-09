"""Recompute classical baselines on precisely the decoder evaluation's deterministic batch pool, CPU only."""
import sys,json,os
from pathlib import Path
E=Path('/var/tmp/realism-94445/enc')
sys.path.insert(0,str(E))
import lib,torch
from lib.config import to_ad
from eval import classical_flow_baselines,mean_depth_baseline
def main():
    torch.set_num_threads(2)
    p=E/'ckpt/teacher-s-v0/report_main.json'
    r=json.loads(p.read_text())
    assert r['complete']
    ck=torch.load(E/'ckpt/teacher-s-v0/last.pt',map_location='cpu',weights_only=True)
    cfg=to_ad(ck['cfg'])
    cfg.data.index=r['evaluation']['index'];cfg.data.batch_size=r['evaluation']['batch_size'];cfg.data.workers=2
    n=r['evaluation']['max_batches']
    baselines={sp:classical_flow_baselines(cfg,sp,max_batches=n,device='cpu') for sp in ('val','heldout')}
    for sp,groups in baselines.items():
     for g,row in groups.items():
      assert row['n']==r[sp]['rgb/'+g+'/n_samples'],(sp,g,row['n'],r[sp].get('rgb/'+g+'/n_samples'))
    r['baseline_flow']=baselines
    r['baseline_depth']=mean_depth_baseline(cfg,device='cpu',val_batches=n)
    r['evaluation']['baseline_batches']=n
    r['evaluation']['classical_baseline_same_sample_pool']=True
    tmp=p.with_suffix('.json.tmp');tmp.write_text(json.dumps(r,indent=1));os.replace(tmp,p)
    print('PASS: baseline per-domain sample counts exactly match model evaluation')
    print(json.dumps(baselines))
    print('depth',r['baseline_depth'])

if __name__=='__main__':
    main()
