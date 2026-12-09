"""real2_chaos.py BUILD_TAG_PREFIX : chaos-averaged real2-dev change.
The m3ed forest flights are chaotic: a no-op change (bin/host_venc_dpf_null = prior sigma 50, + ENC_PERT_NOISE 0..0.05) moves
forest_into_forest_1-01 between 3.8 and 6.2 m, and the single reference run (3.96 m) is a lucky draw. So real2 is scored as
(mean over the build's replicates results/<PREFIX>.r<n>) vs (mean over the null replicates results/gt_null.n<n>), paired per flight.
Prints: 'P SE' (percent change of the set mean, se from the per-flight paired differences)."""
import json, sys, glob
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[1] / 'results'
fl = sorted(p.name.split('__')[1][:-5] for p in R.glob('ref/real2-dev__*.json'))
def rep(pattern):
    ds = sorted(glob.glob(str(R / pattern)))
    M = np.array([[json.loads((Path(d) / f'real2-dev__{f}.json').read_text())['unaligned'] for f in fl] for d in ds
                  if all((Path(d) / f'real2-dev__{f}.json').exists() for f in fl)])
    return M
B, N = rep(sys.argv[1] + '.r*'), rep('gt_null.n*')
b, n = B.mean(0), N.mean(0); d = b - n
print(f"{100 * d.mean() / n.mean():.2f} {100 * d.std(ddof=1) / np.sqrt(len(d)) / n.mean():.2f} {len(B)} {len(N)}")
