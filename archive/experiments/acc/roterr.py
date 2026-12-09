import numpy as np, sys, subprocess, glob, os

def q2m(q):
    x,y,z,w=q.T; n=np.sqrt(x*x+y*y+z*z+w*w); x,y,z,w=x/n,y/n,z/n,w/n
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1).reshape(-1,3,3)
def logm(R):
    c=np.clip((np.trace(R,axis1=1,axis2=2)-1)/2,-1,1); a=np.arccos(c)
    v=np.stack([R[:,2,1]-R[:,1,2],R[:,0,2]-R[:,2,0],R[:,1,0]-R[:,0,1]],1)
    return v/np.maximum(2*np.sin(a),1e-9)[:,None]*a[:,None]
b=sys.argv[1]
for d in sys.argv[2:]:
    o='/tmp/claude-94445/re.f64'; subprocess.run([b,d,o],capture_output=True)
    e=np.fromfile(o).reshape(-1,13); g=np.fromfile(d+'/gt.f64').reshape(-1,7)
    Re=q2m(e[:,3:7]); Rg=q2m(g[:len(e),3:7])
    err=logm(Rg@Re.transpose(0,2,1))   # world(c0)-frame error
    ang=np.degrees(np.linalg.norm(err,axis=1))
    print(os.path.basename(d), ' '.join(f'{ang[i]:5.1f}' for i in range(0,len(ang),100)), ' axis@end', np.round(err[-1]/max(np.linalg.norm(err[-1]),1e-9),2))
