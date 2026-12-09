import sys, glob, json, numpy as np
for n in sys.argv[1:]:
    f = np.concatenate([np.load(p)[1:] for p in sorted(glob.glob(f'/var/tmp/realism-94445/solverwork/sb/{n}/*/fuel.npy'))])
    rows = json.load(open(f'/var/tmp/realism-94445/solverwork/sb/{n}.json'))
    print(f'{n:12s} worst {f.max():,.0f}  p99.9 {np.percentile(f, 99.9):,.0f}  p99 {np.percentile(f, 99):,.0f}  mean {f.mean():,.0f}  ate {np.mean([r["ate"] for r in rows]):.3f}  frames {len(f)}')
