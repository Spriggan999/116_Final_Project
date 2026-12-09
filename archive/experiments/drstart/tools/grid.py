"""grid.py SUITE BIN:PH[,BIN:PH...] -> per variant: mov/sta mean rmse (per-recording averaged) and % vs C"""
import sys, numpy as np
from sim import *
suite = sys.argv[1]; draws = [x.split(':') for x in sys.argv[2].split(',')]
R = [dict(r, _b=(b, ph)) for b, ph in draws for r in runs(suite, b, int(ph))]
import json, os
for b, ph in draws:
    NUF = f'/var/tmp/realism-94445/drstart/res/nu_{"Cdbg" + b.replace("host_rf_rf_os4", "")}_p{ph}.json'
    if os.path.exists(NUF):
        nd = json.load(open(NUF))
        for r in R:
            if r.get('_b') != (b, ph): continue
            k = f"{suite}|{r['feed'].parent.name}__{r['feed'].name}|{r['skip']}"
            if k in nd: r['nu'] = np.array(nd[k]['nu']).mean(1)
V = {'C': None}
exec(open(sys.argv[3]).read()) if len(sys.argv) > 3 else None
def score(P):
    res = {}
    for r in R:
        u = r['un'] if P is None else (run_retro if P.get('retro') else run_cv if P.get('cv') else run_variant)(r, dict(P))[0]
        res.setdefault((r['group'], r['rec']), []).append((r['un'], u))
    out = []
    for g in ['mov', 'sta', 'ALL']:
        ks = [k for k in res if g == 'ALL' or k[0] == g]
        if not ks: continue
        b = np.array([np.mean([x[0] for x in res[k]]) for k in ks]); c = np.array([np.mean([x[1] for x in res[k]]) for k in ks])
        d = c - b; se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        out.append(f'{g} {c.mean():.3f} {100*d.mean()/b.mean():+.1f}% (se {100*se/b.mean():.1f}) {int((d<0).sum())}/{len(d)}')
    return ' | '.join(out)
for name, P in V.items(): print(f'{name:28s}', score(P), flush=True)
