import sys, numpy as np, subprocess, os
b, feed = sys.argv[1], sys.argv[2]
ef = '/tmp/claude-94445/s/485853223636/scratchpad/d.f64'
r = subprocess.run([b, feed, ef], capture_output=True, text=True, env=dict(os.environ, VR_SKIP='0')); print(r.stdout.strip()[-200:])
n = int(open(feed + '/shape.txt').read().split()[0]); gt = np.fromfile(feed + '/gt.f64').reshape(n, 7)
e = np.fromfile(ef); k = e.size // n; e = e.reshape(n, k)
gp = gt[:, :3] - gt[0, :3]; ep = e[:, :3]
# gt in c0 frame? assume gt already T_c0_ck
err = np.linalg.norm(ep - gp, axis=1)
vg = np.linalg.norm(np.diff(gp, axis=0), axis=1) / 0.05; ve = np.linalg.norm(np.diff(ep, axis=0), axis=1) / 0.05
for i in range(int(os.environ.get("A",0)), int(os.environ.get("B",n)), int(os.environ.get("S",n//12))):
    print(f'{i:5d} err {err[i]:6.2f}  |gt| {np.linalg.norm(gp[i]):6.2f}  vgt {vg[min(i, n-2)]:5.2f} vest {ve[min(i, n-2)]:5.2f}')
