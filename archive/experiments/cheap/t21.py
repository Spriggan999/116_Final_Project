import numpy as np, glob
exec(open('dtf.py').read().split('if __name__')[0])
for d in sorted(glob.glob('/dev/shm/s3/feeds/s3-dev/*'))[:6]:
    a=run(d,rot=True,gtrot=True); b=run(d,rot=True,obias=True); c=run(d,rot=True,obias=True,berr=np.array([0,0.03,0]))
    print(d[-12:], 'gt %.4f'%(a[:,4].mean()/0.05), 'obias %.4f'%(b[:,4].mean()/0.05), 'obias+0.03err %.4f'%(c[:,4].mean()/0.05))
