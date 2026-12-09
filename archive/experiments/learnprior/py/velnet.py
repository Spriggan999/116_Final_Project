"""Learned velocity prior (TLIO/RoNIN style): window of gravity-aligned IMU (per-frame means) -> velocity in the
heading frame of the window's last frame + log sigma. usage: velnet.py --win 40 --frac 1.0 --tag NAME"""
import numpy as np, torch, argparse, time, json, sys
from lp import L
torch.set_num_threads(6)
def load(split):
    D=np.load(f'{L}/cache/{split}.npz'); return {k: D[k] for k in ('aw','ww','yaw','vw','kinds','names','cfgs')}
def scene_of(n):
    p=str(n).split('/')[-1].split('-'); return '-'.join(p[:3]) if p[0]=='ProcTHOR' else '-'.join(p[:2])
def windows(D, win, stride, tilt_deg=0.0, rng=None, idx=None):
    """X (n, win, 6) heading-frame [a_h (gravity removed, up comp - g), w_h], Y (n,3) heading-frame velocity."""
    aw=D['aw'].astype(np.float32); ww=D['ww'].astype(np.float32); yaw=D['yaw']; vw=D['vw']
    F,N,_=aw.shape; flights=range(F) if idx is None else idx
    ks=np.arange(win-1,N,stride); Xs=[];Ys=[];G=[]
    for f in flights:
        a=aw[f].copy(); w=ww[f].copy()
        if tilt_deg>0:   # constant small tilt error per flight-window block
            th=np.radians(tilt_deg)*rng.standard_normal(2)
            Rx=np.array([[1,0,0],[0,np.cos(th[0]),-np.sin(th[0])],[0,np.sin(th[0]),np.cos(th[0])]]); Ry=np.array([[np.cos(th[1]),0,np.sin(th[1])],[0,1,0],[-np.sin(th[1]),0,np.cos(th[1])]])
            R=(Rx@Ry).astype(np.float32); a=a@R.T; w=w@R.T
        a[:,2]-=9.81
        idxw=ks[:,None]+np.arange(-win+1,1)[None,:]
        c=np.cos(yaw[f][ks]).astype(np.float32)[:,None]; s=np.sin(yaw[f][ks]).astype(np.float32)[:,None]
        A=a[idxw]; Wv=w[idxw]
        def rot(V): return np.stack([c*V[...,0]+s*V[...,1], -s*V[...,0]+c*V[...,1], V[...,2]],-1)
        X=np.concatenate([rot(A),rot(Wv)],-1); v=vw[f][ks]
        Y=np.stack([c[:,0]*v[:,0]+s[:,0]*v[:,1], -s[:,0]*v[:,0]+c[:,0]*v[:,1], v[:,2]],-1)
        Xs.append(X); Ys.append(Y); G.append(np.full(len(ks),f))
    return np.concatenate(Xs).astype(np.float32), np.concatenate(Ys).astype(np.float32), np.concatenate(G)
class Net(torch.nn.Module):
    def __init__(s, win, h, arch='mlp'):
        super().__init__(); s.arch=arch
        if arch=='mlp':
            s.f=torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(win*6,h), torch.nn.GELU(), torch.nn.Linear(h,h), torch.nn.GELU(), torch.nn.Linear(h,6))
        elif arch.startswith('pool'):   # time-pooled input (mean of p frames), small ReLU MLP
            s.p=int(arch[4:]); s.f=torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(win//s.p*6,h), torch.nn.ReLU(), torch.nn.Linear(h,h), torch.nn.ReLU(), torch.nn.Linear(h,6))
        elif arch=='relu':
            s.f=torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(win*6,h), torch.nn.ReLU(), torch.nn.Linear(h,h), torch.nn.ReLU(), torch.nn.Linear(h,6))
        else:   # small temporal conv
            s.f=torch.nn.Sequential(torch.nn.Conv1d(6,h//2,5,stride=2), torch.nn.GELU(), torch.nn.Conv1d(h//2,h//2,5,stride=2), torch.nn.GELU(),
                                    torch.nn.Flatten(), torch.nn.LazyLinear(h), torch.nn.GELU(), torch.nn.Linear(h,6))
    def forward(s,x):
        if s.arch.startswith('pool'): x=x.reshape(x.shape[0],x.shape[1]//s.p,s.p,x.shape[2]).mean(2)
        elif s.arch not in ('mlp','relu'): x=x.transpose(1,2)
        o=s.f(x); return o[:,:3], o[:,3:].clamp(-4,2)
def evaluate(net, X, Y, mu, sd):
    with torch.no_grad():
        m,ls=net((torch.from_numpy(X)-mu)/sd)
    m=m.numpy(); s=np.exp(ls.numpy())
    e=m-Y; return e, s, m
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--win',type=int,default=40); ap.add_argument('--h',type=int,default=128)
    ap.add_argument('--frac',type=float,default=1.0); ap.add_argument('--tag',default='v'); ap.add_argument('--epochs',type=int,default=30)
    ap.add_argument('--arch',default='mlp'); ap.add_argument('--tilt',type=float,default=0.7); ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--train',default='train'); ap.add_argument('--val',default='val')
    a=ap.parse_args(); rng=np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    Dt=load(a.train); Dv=load(a.val)
    scenes=sorted(set(scene_of(n) for n in Dt['names'])); rng.shuffle(scenes); keep=set(scenes[:max(1,int(round(a.frac*len(scenes))))])
    idx=[i for i,n in enumerate(Dt['names']) if scene_of(n) in keep]
    X,Y,_=windows(Dt,a.win,3,a.tilt,rng,idx); Xv,Yv,Gv=windows(Dv,a.win,10,0.0,rng)
    print(f'train scenes {len(keep)}/{len(scenes)} flights {len(idx)} samples {len(X)}  val {len(Xv)}', flush=True)
    mu=torch.from_numpy(X.reshape(-1,6).mean(0)); sd=torch.from_numpy(X.reshape(-1,6).std(0)+1e-3)
    net=Net(a.win,a.h,a.arch); net((torch.from_numpy(X[:2])-mu)/sd)
    opt=torch.optim.AdamW(net.parameters(),1e-3,weight_decay=1e-4); Xt=torch.from_numpy(X); Yt=torch.from_numpy(Y)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs); bs=512; best=(1e9,None)
    for ep in range(a.epochs):
        net.train(); perm=torch.randperm(len(X)); t0=time.time()
        for i in range(0,len(X),bs):
            j=perm[i:i+bs]; m,ls=net((Xt[j]-mu)/sd); e=m-Yt[j]
            loss=(0.5*(e/ls.exp())**2+ls).mean() if ep>=3 else (e**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step(); net.eval()
        e,s,_=evaluate(net,Xv,Yv,mu,sd); rm=np.sqrt((e**2).mean(0)); nll=(0.5*(e/s)**2+np.log(s)).mean()
        if ep%5==4 or ep==a.epochs-1: print(f'ep {ep} val rmse f/l/u {rm.round(3)} nll {nll:.3f} z-sd {(e/s).std(0).round(2)} ({time.time()-t0:.0f}s)', flush=True)
    e,s,_=evaluate(net,Xv,Yv,mu,sd); kinds=Dv['kinds'][Gv]
    res=dict(tag=a.tag, win=a.win, h=a.h, arch=a.arch, frac=a.frac, nscenes=len(keep), nflights=len(idx), rmse=np.sqrt((e**2).mean(0)).tolist(),
             zero=np.sqrt((Yv**2).mean(0)).tolist(), per_kind={k: np.sqrt((e[kinds==k]**2).mean(0)).tolist() for k in np.unique(kinds)})
    print(json.dumps(res)); open(f'{L}/logs/velnet.jsonl','a').write(json.dumps(res)+'\n')
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, args=vars(a)), f'{L}/models/{a.tag}.pt')
