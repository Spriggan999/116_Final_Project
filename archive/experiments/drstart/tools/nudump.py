import os, sys, subprocess, numpy as np, json
from concurrent.futures import ThreadPoolExecutor
import ev
tag = sys.argv[1]; b = '/tmp/learned-94445/bin/dr_' + tag; out = {}
for s in ['rsel2', 'rdev2']:
    jobs = ev.suite(s)
    def f(j):
        env = dict(os.environ, VR_SKIP=str(j[3]), DR_DBG='1')
        r = subprocess.run([b, str(j[2])], capture_output=True, text=True, env=env)
        nu = [list(map(int, l.split()[2:])) for l in r.stderr.splitlines() if l.startswith('DRD')]
        return f'{s}|{j[2].parent.name}__{j[2].name}|{j[3]}', nu, r.stdout.strip()
    with ThreadPoolExecutor(6) as p:
        for k, nu, so in p.map(f, jobs): out[k] = dict(nu=nu, so=so)
json.dump(out, open(f'/var/tmp/realism-94445/drstart/res/nu_{tag}_p{os.environ["RF_PHASE"]}.json', 'w'))
