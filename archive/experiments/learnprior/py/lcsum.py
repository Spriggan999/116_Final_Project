import json,sys,numpy as np
pre=sys.argv[1] if len(sys.argv)>1 else 'lc_'
for l in open('/var/tmp/realism-94445/learnprior/logs/velnet.jsonl'):
    r=json.loads(l)
    if not r['tag'].startswith(pre): continue
    pc=r.get('per_cfg',{}); nose=[k for k in pc if k in 'ABCDEFGHIJK']; dec=[k for k in pc if k in 'PQRST']
    agg=lambda ks: np.sqrt(np.mean([np.array(pc[k])**2 for k in ks],0)).round(3) if ks else None
    print(f"{r['tag']:14s} sc {r['nscenes']:3d} fl {r['nflights']:4d} rmse {np.round(r['rmse'],3)} zero {np.round(r['zero'],3)} nll {r['nll']:.2f}  nose {agg(nose)} decoupled {agg(dec)}")
