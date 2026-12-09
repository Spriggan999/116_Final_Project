import numpy as np, glob, sys
from lp import load_npz, body_targets
for pat in sys.argv[1:]:
    fs=sorted(glob.glob(pat)); A=[];S=[];M=[]
    for f in fs:
        fl=load_npz(f); T=body_targets(fl); vh=np.hypot(T['vf'],T['vl']); m=vh>0.3
        ang=np.degrees(np.abs(np.arctan2(T['vl'],T['vf'])))[m]; A.append(ang); S.append(np.sqrt((np.linalg.norm(T['v'],axis=1)**2).mean())); M.append(np.linalg.norm(np.diff(fl['pwb'],axis=0),axis=1).sum())
    a=np.concatenate(A); print(f'{pat}: n={len(fs)} |angle vel-nose| median {np.median(a):.0f} deg, >45: {(a>45).mean():.2f}, >90 (backward): {(a>90).mean():.2f}; rms speed {np.mean(S):.2f}; m/min {np.mean(M):.0f}')
