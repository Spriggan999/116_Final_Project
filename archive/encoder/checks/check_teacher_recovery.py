"""CPU regression checks for resumed teacher evaluation and geometric pose head."""
import sys, math, itertools
from pathlib import Path
ROOT = Path('/var/tmp/realism-94445/enc')
sys.path.insert(0, str(ROOT))
import lib
import torch
import torch.nn as nn
import torch.nn.functional as F
import eval as E
from lib.config import load_config
from lib.synth import synth_batch
from lib.model import gn_pose, _so3_exp

def check():
    torch.set_num_threads(2)
    cfg = load_config(None, ['data.kind=synth','data.height=32','data.width=32','data.batch_size=2','train.amp=false'])
    class TinyEncoder(nn.Module):
        channels = [3,3,3,3]
        def encode(self,x):
            return [F.avg_pool2d(x,s) for s in (4,8,16,32)]
    batches=[synth_batch(2,32,32,seed=i,with_real=False) for i in range(2)]
    original = E.make_loader
    E.make_loader=lambda *args,**kwargs:batches
    try:
        metrics=E.linear_probe(TinyEncoder(),cfg,steps=5,val_batches=2,device='cpu')
    finally:
        E.make_loader=original
    assert metrics and all(math.isfinite(v) for v in metrics.values())
    assert list(itertools.islice(E._repeat_batches([1,2]),5))==[1,2,1,2,1]
    try:
        next(E._repeat_batches([]))
    except ValueError as error:
        assert 'no batches' in str(error)
    else:
        raise AssertionError('empty loader did not fail')
    torch.manual_seed(27)
    x,y=torch.rand(2,80)-0.5,torch.rand(2,80)-0.5
    depth=(torch.rand(2,80)*8+2).requires_grad_()
    R=_so3_exp(torch.randn(2,3)*0.03)
    t=torch.randn(2,3)*0.05
    X=torch.stack([x*depth,y*depth,depth],-1)
    X2=torch.einsum('bij,bnj->bni',R,X)+t[:,None]
    u,v=X2[...,0]/X2[...,2],X2[...,1]/X2[...,2]
    Rp,tp=gn_pose(x,y,u,v,depth,torch.ones_like(x))
    rot_error=(Rp-R).abs().max().item()
    trans_error=(tp-t).norm(dim=1).max().item()
    assert rot_error<1e-4 and trans_error<1e-3,(rot_error,trans_error)
    ((Rp-R).square().sum()+(tp-t).square().sum()).backward()
    assert depth.grad is not None and torch.isfinite(depth.grad).all()
    old,oldcfg,ck=E.load_model(ROOT/'ckpt/teacher-s-v0/last.pt',device='cpu')
    assert ck['step']==3000 and oldcfg.model.get("pose_v",1)==1
    print('PASS: finite-epoch probe and clear empty-loader failure; GN oracle + finite gradients; original v0 checkpoint weights_only load')
    print({'gn_max_R_element_error':rot_error,'gn_max_t_error_m':trans_error,'v0_params':sum(p.numel() for p in old.parameters())})
def check_partial_report():
    import json,tempfile
    from unittest.mock import patch
    cfg=load_config(None, ['train.amp=false'])
    with tempfile.TemporaryDirectory(prefix='teacher-report-check-') as tmp:
        out=Path(tmp)/'report.json'
        fake_model=nn.Identity()
        mocks=[patch.object(E,'load_model',return_value=(fake_model,cfg,{'step':123})),
               patch.object(E,'count_params',return_value={'total':1,'encoder':1,'heads':0}),
               patch.object(E,'evaluate',return_value=({'rgb/all/flow_epe_valid':1.0},[])),
               patch.object(sys,'argv',['eval.py','--ckpt','unused','--out',str(out),'--probes'])]
        for mock in mocks:mock.start()
        try:
            with patch.object(E,'probe_vs_random',side_effect=RuntimeError('probe interrupted')):
                try:E.main()
                except RuntimeError:pass
                else:raise AssertionError('injected interruption was not raised')
            partial=json.loads(out.read_text())
            assert partial['complete'] is False and partial['stage']=='validated-val' and 'val' in partial
            with patch.object(E,'probe_vs_random',return_value={'trained':{},'random':{}}):E.main()
            complete=json.loads(out.read_text())
            assert complete['complete'] is True and complete['stage']=='completed'
            assert not out.with_suffix('.json.tmp').exists()
        finally:
            for mock in reversed(mocks):mock.stop()
    print('PASS: interrupted probes preserve atomic validation report; successful rerun marks completed')

if __name__=='__main__':
    check()
    check_partial_report()
