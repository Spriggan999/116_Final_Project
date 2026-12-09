"""Learned velocity prior, lazy batches (low memory). Window of gravity-aligned IMU (per-frame means, heading frame of the
window's last frame) -> velocity (forward, lateral, up) + log sigma.
usage: velnet2.py --win 40 --h 64 --arch relu --frac 1.0 --tag NAME [--steps 20000]"""
import numpy as np, torch, argparse, time, json
from lp import L
from velnet import Net, scene_of
import os; torch.set_num_threads(int(os.environ.get('VN_THREADS','6')))
def loadcat(splits):
    Ds=[np.load(f'{L}/cache/{sp}.npz') for sp in splits.split(',')]
    return {k: np.concatenate([D[k] for D in Ds]) for k in ('aw','ww','vw','yaw','kinds','names','cfgs')}
class Data:
    def __init__(s, split, idx=None):
        D=loadcat(split); sel=slice(None) if idx is None else idx
        s.A=torch.from_numpy(np.concatenate([D['aw'][sel],D['ww'][sel]],-1).astype(np.float32))
        s.V=torch.from_numpy(D['vw'][sel].astype(np.float32)); s.Y=torch.from_numpy(D['yaw'][sel].astype(np.float32))
        s.kinds=D['kinds'][sel]; s.names=D['names'][sel]; s.cfgs=D['cfgs'][sel]
    def batch(s, f, k, win, tilt=0.0, gen=None, yawaug=0, dropgz=0):
        t=k[:,None]+torch.arange(-win+1,1)[None,:]
        X=s.A[f[:,None],t].clone()                       # (B,win,6) z-up world
        if tilt>0:
            th=torch.randn(len(f),2,generator=gen)*np.radians(tilt); cx,sx,cy,sy=th[:,0].cos(),th[:,0].sin(),th[:,1].cos(),th[:,1].sin()
            o=torch.zeros_like(cx); i=torch.ones_like(cx)
            Rx=torch.stack([i,o,o,o,cx,-sx,o,sx,cx],-1).view(-1,3,3); Ry=torch.stack([cy,o,sy,o,i,o,-sy,o,cy],-1).view(-1,3,3); R=Rx@Ry
            X=torch.cat([torch.einsum('bij,btj->bti',R,X[...,:3]),torch.einsum('bij,btj->bti',R,X[...,3:])],-1)
        X[...,2]-=9.81
        y=s.Y[f,k]
        if yawaug: y=torch.rand(len(f),generator=gen)*(2*np.pi) if gen is not None else torch.from_numpy(np.random.default_rng(len(f)).uniform(0,2*np.pi,len(f)).astype(np.float32))
        c=y.cos()[:,None]; sn=y.sin()[:,None]
        def rot(V): return torch.stack([c*V[...,0]+sn*V[...,1], -sn*V[...,0]+c*V[...,1], V[...,2]],-1)
        X=torch.cat([rot(X[...,:3]),rot(X[...,3:])],-1)
        if dropgz: X[...,5]=0
        v=s.V[f,k]; T=torch.stack([c[:,0]*v[:,0]+sn[:,0]*v[:,1], -sn[:,0]*v[:,0]+c[:,0]*v[:,1], v[:,2]],-1)
        return X, T
def val_set(D, win, stride=10, yawaug=0, dropgz=0):
    F,N=D.A.shape[:2]; ks=torch.arange(win-1,N,stride); f=torch.arange(F).repeat_interleave(len(ks)); k=ks.repeat(F)
    X,T=D.batch(f,k,win,yawaug=yawaug,dropgz=dropgz); return X,T,f.numpy()
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--win',type=int,default=40); ap.add_argument('--h',type=int,default=64)
    ap.add_argument('--frac',type=float,default=1.0); ap.add_argument('--tag',default='v'); ap.add_argument('--steps',type=int,default=20000)
    ap.add_argument('--arch',default='relu'); ap.add_argument('--tilt',type=float,default=0.7); ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--train',default='train'); ap.add_argument('--val',default='val'); ap.add_argument('--bs',type=int,default=512)
    ap.add_argument('--kinds',default=''); ap.add_argument('--yawaug',type=int,default=0); ap.add_argument('--dropgz',type=int,default=0); ap.add_argument('--fflights',type=float,default=1.0)   # restrict training kinds, e.g. room
    a=ap.parse_args(); rng=np.random.default_rng(a.seed); torch.manual_seed(a.seed); gen=torch.Generator().manual_seed(a.seed)
    D0=loadcat(a.train); names=D0['names']; kinds=D0['kinds']
    scenes=sorted(set(scene_of(n) for n in names)); rng.shuffle(scenes); keep=set(scenes[:max(1,int(round(a.frac*len(scenes))))])
    idx=np.array([i for i,n in enumerate(names) if scene_of(n) in keep and (not a.kinds or kinds[i] in a.kinds.split(','))])
    if a.fflights<1:   # same scenes, fewer flights per scene (quantity vs diversity)
        keepf=[]; 
        for sc in keep:
            ii=[i for i in idx if scene_of(names[i])==sc]; rng.shuffle(ii); keepf+=ii[:max(1,int(round(a.fflights*len(ii))))]
        idx=np.array(sorted(keepf))
    Dt=Data(a.train,idx); Dv=Data(a.val); Xv,Tv,Gv=val_set(Dv,a.win,dropgz=a.dropgz)
    print(f'train scenes {len(keep)}/{len(scenes)} flights {len(idx)}  val windows {len(Xv)}', flush=True)
    Xs,_=Dt.batch(torch.randint(0,len(idx),(20000,),generator=gen), torch.randint(a.win-1,Dt.A.shape[1],(20000,),generator=gen), a.win, yawaug=a.yawaug, dropgz=a.dropgz, gen=gen)
    mu=Xs.reshape(-1,6).mean(0); sd=Xs.reshape(-1,6).std(0)+1e-3
    net=Net(a.win,a.h,a.arch); net((Xs[:2]-mu)/sd)
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); sched=torch.optim.lr_scheduler.OneCycleLR(opt,2e-3,total_steps=a.steps)
    t0=time.time()
    def evaluate():
        net.eval()
        with torch.no_grad():
            m,ls=[torch.cat(z) for z in zip(*[net((Xv[i:i+8192]-mu)/sd) for i in range(0,len(Xv),8192)])]
        net.train(); e=(m-Tv).numpy(); s=ls.exp().numpy(); return e,s,m.numpy()
    for it in range(a.steps):
        f=torch.randint(0,len(idx),(a.bs,),generator=gen); k=torch.randint(a.win-1,Dt.A.shape[1],(a.bs,),generator=gen)
        X,T=Dt.batch(f,k,a.win,a.tilt,gen,a.yawaug,a.dropgz); m,ls=net((X-mu)/sd); e=m-T
        loss=(0.5*(e/ls.exp())**2+ls).mean() if it>a.steps//10 else (e**2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (it+1)%(a.steps//5)==0:
            e,s,_=evaluate(); print(f'it {it+1} val rmse f/l/u {np.sqrt((e**2).mean(0)).round(3)} nll {(0.5*(e/s)**2+np.log(s)).mean():.3f} z-sd {(e/s).std(0).round(2)} ({time.time()-t0:.0f}s)', flush=True)
    e,s,_=evaluate(); kv=Dv.kinds[Gv]
    res=dict(yawaug=a.yawaug, dropgz=a.dropgz, fflights=a.fflights, seed=a.seed, tag=a.tag, win=a.win, h=a.h, arch=a.arch, frac=a.frac, kinds=a.kinds, nscenes=len(keep), nflights=len(idx), steps=a.steps,
             rmse=np.sqrt((e**2).mean(0)).round(4).tolist(), nll=float((0.5*(e/s)**2+np.log(s)).mean()), zero=np.sqrt((Tv.numpy()**2).mean(0)).round(4).tolist(),
             per_kind={k: np.sqrt((e[kv==k]**2).mean(0)).round(4).tolist() for k in np.unique(kv)},
             per_cfg={k: np.sqrt((e[Dv.cfgs[Gv]==k]**2).mean(0)).round(4).tolist() for k in np.unique(Dv.cfgs[Gv])})
    print(json.dumps(res)); open(f'{L}/logs/velnet.jsonl','a').write(json.dumps(res)+'\n')
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, args=vars(a)), f'{L}/models/{a.tag}.pt')
