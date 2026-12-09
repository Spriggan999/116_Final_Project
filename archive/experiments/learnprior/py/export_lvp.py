"""export_lvp.py TAG OUT.h : ReLU MLP velnet checkpoint -> C header for vins_lp (LVP=1)."""
import sys, torch, numpy as np
ck=torch.load(f'/var/tmp/realism-94445/learnprior/models/{sys.argv[1]}.pt',weights_only=True); a=ck['args']; assert a['arch']=='relu'
st=ck['state']; W=a['win']; H=a['h']
if a.get('dropgz',0):   # yaw-rate channel was zeroed in training: remove it from the first layer
    w=st['f.1.weight'].clone().view(H,W,6); w[:,:,5]=0; st['f.1.weight']=w.view(H,W*6); mu=ck['mu'].clone(); mu[5]=0; ck['mu']=mu; sd=ck['sd'].clone(); sd[5]=1; ck['sd']=sd
def arr(name, t): v=np.asarray(t,np.float32).ravel(); return f'static const float {name}[{len(v)}] = {{' + ', '.join(f'{x:.9e}f' for x in v) + '};\n'
out=f'// learned velocity prior: {sys.argv[1]} (velnet.py, win {W} frames, hidden {H}, ReLU); input (t, [a_h - g z, w_h]) normalized by MU/SD\n'
out+=f'#define LVP_WIN {W}\n#define LVP_H {H}\n'
out+=arr('LVP_MU',ck['mu'])+arr('LVP_SD',ck['sd'])
out+=arr('LVP_W1',st['f.1.weight'])+arr('LVP_B1',st['f.1.bias'])+arr('LVP_W2',st['f.3.weight'])+arr('LVP_B2',st['f.3.bias'])+arr('LVP_W3',st['f.5.weight'])+arr('LVP_B3',st['f.5.bias'])
open(sys.argv[2],'w').write(out); print('wrote',sys.argv[2])
