"""compare vins velocity error with the learned net's error on feed sets (true attitude for the net)."""
import numpy as np, torch, sys, glob, os
from lp import L, qmat
from velnet import Net, windows
tag=sys.argv[1]; cache=sys.argv[2]; est=sys.argv[3]
ck=torch.load(f'{L}/models/{tag}.pt',weights_only=True); a=ck['args']
net=Net(a['win'],a['h'],a['arch']); 
D=dict(np.load(f'{L}/cache/{cache}.npz'))
X,Y,G=windows(D,a['win'],1,0.0,np.random.default_rng(0))
if a['arch']!='mlp': net(torch.zeros(2,a['win'],6))
net.load_state_dict(ck['state']); net.eval()
with torch.no_grad(): m,ls=net((torch.from_numpy(X)-ck['mu'])/ck['sd'])
m=m.numpy(); s=np.exp(ls.numpy()); W=a['win']
rows=[]
for f,name in enumerate(D['names']):
    p=f'{L}/est/{est}/'+name.replace('/','__')+'.npy'
    if not os.path.exists(p): continue
    e=np.load(p).astype(np.float64); sel=G==f
    # world z-up frame: Rzb (N,3,3) body->zup; camera vel in zup: Rzb Rbc v_cam
    Rzb=D['Rzb'][f].astype(np.float64); Rbc=D['Rcb'][f].T.astype(np.float64)
    vz_true=D['vw'][f].astype(np.float64)
    # est cam velocity -> zup using TRUE attitude (attitude error is small vs vel error)
    ve=np.einsum('nij,jk,nk->ni',Rzb,Rbc,e[:,7:10])
    ks=np.arange(W-1,1200); yaw=D['yaw'][f][ks]; c,s_=np.cos(yaw),np.sin(yaw)
    def toh(v): return np.stack([c*v[:,0]+s_*v[:,1],-s_*v[:,0]+c*v[:,1],v[:,2]],-1)
    vt=toh(vz_true[ks]); vv=toh(ve[ks]); vn=m[sel]; sn=s[sel]
    rows.append(dict(name=name,kind=str(D['kinds'][f]),ev=vv-vt,en=vn-vt,sn=sn,vt=vt))
ev=np.concatenate([r['ev'] for r in rows]); en=np.concatenate([r['en'] for r in rows]); vt=np.concatenate([r['vt'] for r in rows]); sn=np.concatenate([r['sn'] for r in rows])
print(f'{len(rows)} flights; rms true v {np.sqrt((vt**2).mean(0)).round(3)}')
print('vins rmse f/l/u', np.sqrt((ev**2).mean(0)).round(3), ' net rmse', np.sqrt((en**2).mean(0)).round(3), ' corr', [round(np.corrcoef(ev[:,i],en[:,i])[0,1],2) for i in range(3)])
for k in sorted(set(r['kind'] for r in rows)):
    a_=np.concatenate([r['ev'] for r in rows if r['kind']==k]); b_=np.concatenate([r['en'] for r in rows if r['kind']==k])
    print(f'  {k:7s} vins {np.sqrt((a_**2).mean(0)).round(3)} net {np.sqrt((b_**2).mean(0)).round(3)}')
# per flight vins err vs net err (forward)
def ma(x,n): 
    c=np.cumsum(np.vstack([np.zeros((1,3)),x]),0); return (c[n:]-c[:-n])/n
for n in (20,100):
    A=np.concatenate([ma(r['ev'],n) for r in rows]); B=np.concatenate([ma(r['en'],n) for r in rows])
    print(f'window {n/20:.0f}s: vins {np.sqrt((A**2).mean(0)).round(3)} net {np.sqrt((B**2).mean(0)).round(3)} corr {[round(np.corrcoef(A[:,i],B[:,i])[0,1],2) for i in range(3)]}')
