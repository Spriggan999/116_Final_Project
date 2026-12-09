# train_hdr.py OUT_BASE ELL SETS(comma) WHICH(comma or -) : trains RFF GP speed model, writes OUT_BASE.npz (+ header via gen_header.py)
import sys, subprocess
from gp2 import *
out, ell, ts, wh = sys.argv[1], float(sys.argv[2]), tuple(sys.argv[3].split(',')), [w for w in sys.argv[4].split(',') if w and w!='-']
m=train(wh,ts,ell=ell)
np.savez(out+'.npz',Wr=m.Wr,b=m.b,w=m.w.ravel(),mu=m.mu,sd=m.sd)
subprocess.run(['python3',CH+'gen_header.py',out+'.npz',out+'.h','2'],check=True)
