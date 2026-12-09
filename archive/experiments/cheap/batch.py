from load import *
import pickle
def build():
    fl=flights()
    N=len(fl); K=1200
    P=np.stack([f['gt'][:K,:3] for f in fl]); Q=np.stack([f['gt'][:K,3:7] for f in fl])
    W=np.stack([f['imu'][:K*10,4:7].reshape(K,10,3).sum(1)*0.005 for f in fl])@Rci.T   # rotation vec per frame (cam), frame k covers (k-1,k]
    A=np.stack([f['imu'][:K*10,1:4].reshape(K,10,3).mean(1) for f in fl])@Rci.T       # mean specific force per frame (cam)
    sets=np.array([f['set'] for f in fl]); fx=np.array([f['cfg']['fx'] for f in fl])
    np.savez('batch.npz',P=P,Q=Q,W=W,A=A,sets=sets,fx=fx,names=np.array([f['name'] for f in fl]))
if __name__=='__main__': build()
