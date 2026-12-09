from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
D=s3(); V=targets(D); gp=np.load(CH+'gp_pred_s3_aug.npy'); r=rule(D)
idx=[int(a) for a in sys.argv[1:]] or [0,30,60]
fig,ax=plt.subplots(len(idx),1,figsize=(16,4*len(idx)))
t=np.arange(1200)*DT
th=ema(np.linalg.norm(D['A'],axis=-1)-9.81,0.25,0)
for a,i in zip(ax,idx):
    a.plot(t,V[i,:,2],'k',label='fwd'); a.plot(t,V[i,:,0],'gray',label='lat'); a.plot(t,V[i,:,1],'c',lw=.5,label='vert(cam y)')
    a.plot(t,D['W'][i,:,1]/DT-D['B'][i],'r',lw=.5,label='yaw rate'); a.plot(t,1.1*gp[i],'b',label='gp'); a.plot(t,r[i],'g',label='rule')
    a.plot(t,th[i],'m',lw=.7,label='|f|-g ema'); a.plot(t,ema(D['W'][i:i+1,:,0]/DT,0.1,0)[0],'y',lw=.5,label='pitch rate')
    a.set_xlim(0,30); a.set_ylim(-1.5,2); a.grid(); a.set_title(f"{D['sets'][i]} {D['names'][i]}")
ax[0].legend(ncol=8)
plt.tight_layout(); plt.savefig('viz.png',dpi=60)
