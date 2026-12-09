from sim import *
def sat_bias(Wy, WP=0.639, WN=0.657, delta=0.06, kmin=0.02, clipc=0.03, both=True):
    # Wy (N,K) per-frame yaw increments (rad). returns bias estimate per frame (rad/s), used at frame k (before update)
    g=Wy/DT; n=Wy.shape[0]
    bp=np.zeros(n); bn=np.zeros(n); cp=np.zeros(n); cn=np.zeros(n); bh=np.zeros(n); out=np.zeros_like(g)
    for k in range(Wy.shape[1]):
        out[:,k]=bh
        x=g[:,k]
        mp=np.abs(x-WP-bh)<delta; mn=np.abs(x+WN-bh)<delta
        cp+=mp; cn+=mn
        kp=np.maximum(1/np.maximum(cp,1),kmin); kn=np.maximum(1/np.maximum(cn,1),kmin)
        bp=np.where(mp,bp+kp*np.clip(x-WP-bp,-clipc,clipc),bp)
        bn=np.where(mn,bn+kn*np.clip(x+WN-bn,-clipc,clipc),bn)
        hp=cp>0; hn=cn>0
        if both: bh=np.where(hp&hn,0.5*(bp+bn),np.where(hp,bp,np.where(hn,bn,0)))
        else: bh=np.where(hp|hn,(cp*bp+cn*bn)/np.maximum(cp+cn,1),0)
    return out
if __name__=='__main__':
    b=np.load('bias_true.npy')[:,1]
    for kw in [dict(),dict(delta=0.1),dict(kmin=0.01),dict(clipc=0.01),dict(both=False)]:
        B=sat_bias(W[:,:,1],**kw)
        e=B-b[:,None]
        print(kw,'rms err at 5s %.4f 10s %.4f 30s %.4f 60s %.4f'%tuple(np.sqrt((e[:,kk]**2).mean()) for kk in [100,200,600,1199]),'max abs end %.4f'%np.abs(e[:,-1]).max())
